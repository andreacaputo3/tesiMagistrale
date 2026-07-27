// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

import "./FLToken.sol";
import "@openzeppelin/contracts/access/Ownable.sol";

contract DecentralizedFL is Ownable {

    // STRUCTS

    struct Client {
        uint256 totalScore;
        uint256 numUpdates;
        uint256 reward;
        address wallet;
        bool registered;
        uint256 trust;
        bool isActive;
    }

    struct Round {
        uint256 roundId;
        RoundPhase phase;
        uint256 phaseDeadline;
        uint256 numSubmissions;
        uint256 aggregatorId;
        bytes32 globalModelHash;
        bool finalized;
    }

    struct ModelSubmission {
        bytes32 modelHash;
        string ipfsCid;
        uint256 numExamples;
        uint256 timestamp;
        bool submitted;
        uint loss;
        uint256 accuracy;
    }

    enum RoundPhase {
        IDLE,
        TRAINING,
        SUBMISSION,
        AGGREGATION,
        VALIDATION,
        COMPLETE
    }

    // STATE

    FLToken public token;

    mapping(uint256 => Client) public clients;
    uint256[] public activeClientIds;
    uint256 public clientCount;

    Round public currentRound;
    mapping(uint256 => string) public globalModelCID;
    mapping(uint256 => bytes32) public globalModelHashes;
    mapping(uint256 => mapping(uint256 => ModelSubmission)) public submissions;
    mapping(uint256 => mapping(uint256 => uint256)) public clientAccuracy;
    mapping(uint256 => mapping(uint256 => uint256)) public clientLoss;
    mapping(uint256 => mapping(uint256 => bool)) public hasVoted;
    mapping(uint256 => mapping(uint256 => bool)) public validationVotes;
    mapping(uint256 => uint256) public approvalCount;
    mapping(uint256 => uint256) public rejectionCount;

    mapping(address => uint256) public walletToClientId;
    mapping(address => bool) public walletRegistered;

    mapping(uint256 => mapping(uint256 => uint256)) public clientContribution;
    mapping(uint256 => mapping(uint256 => bool)) public contributionSet;
    mapping(uint256 => mapping(uint256 => uint256)) public performanceScores;

    uint256[] public voters;

    uint256 public minClientsPerRound = 2;
    uint256 public phaseDuration = 120 seconds;
    uint256 public minTrustForAggregation = 30;

    uint256 public emaAlpha = 80;

    // EVENTS

    event ClientRegistered(uint256 clientId, address wallet);
    event RoundStarted(uint256 roundId, uint256 deadline);
    event ModelSubmitted(uint256 roundId, uint256 clientId, bytes32 modelHash, string ipfsCid);
    event AggregatorSelected(uint256 roundId, uint256 aggregatorId);
    event AggregationSubmitted(uint256 roundId, bytes32 globalModelHash, string ipfsCid);
    event RoundFinalized(uint256 roundId, bytes32 globalModelHash);
    event TrustUpdated(uint256 clientId, uint256 oldTrust, uint256 newTrust);
    event RewardDistributed(uint256 clientId, uint256 amount);
    event PerformanceScored(uint256 roundId, uint256 clientId, uint256 perfScore);

    modifier onlyCurrentAggregator() {
        require(
            currentRound.phase == RoundPhase.AGGREGATION,
            "Not in aggregation phase"
        );
        require(
            msg.sender == clients[currentRound.aggregatorId].wallet,
            "Only current aggregator"
        );
        _;
    }

    // CONSTRUCTOR

    constructor(address _tokenAddress) {
        token = FLToken(_tokenAddress);
        currentRound.roundId = 0;
        currentRound.phase = RoundPhase.IDLE;
    }

    // ADMIN

    function setEmaAlpha(uint256 _alpha) public onlyOwner {
        require(_alpha >= 50 && _alpha <= 95, "Alpha fuori range [50, 95]");
        emaAlpha = _alpha;
    }

    // CLIENT MANAGEMENT

    function registerClient(uint256 _clientId, address _wallet) public {
        require(_wallet != address(0), "Invalid wallet");
        require(msg.sender == _wallet, "Wallet must self-register");
        require(!clients[_clientId].registered, "Already registered");
        require(!walletRegistered[_wallet], "Wallet already registered");

        clients[_clientId] = Client({
            totalScore: 0,
            numUpdates: 0,
            reward: 0,
            wallet: _wallet,
            registered: true,
            trust: 50,
            isActive: true
        });

        walletToClientId[_wallet] = _clientId;
        walletRegistered[_wallet] = true;
        activeClientIds.push(_clientId);
        clientCount++;

        emit ClientRegistered(_clientId, _wallet);
    }

    function setClientActive(uint256 _clientId, bool _active) public {
        require(clients[_clientId].registered, "Not registered");
        require(
            msg.sender == clients[_clientId].wallet || msg.sender == owner(),
            "Not authorized"
        );
        clients[_clientId].isActive = _active;
    }

    // ROUND MANAGEMENT

    function startNewRound() public {
        require(
            currentRound.phase == RoundPhase.IDLE ||
            currentRound.phase == RoundPhase.COMPLETE,
            "Round in progress"
        );
        require(getActiveClientCount() >= minClientsPerRound, "Not enough clients");

        currentRound.roundId++;
        currentRound.phase = RoundPhase.TRAINING;
        currentRound.phaseDeadline = block.timestamp + phaseDuration;
        currentRound.numSubmissions = 0;
        currentRound.aggregatorId = 0;
        currentRound.globalModelHash = bytes32(0);
        currentRound.finalized = false;
        delete voters;
        approvalCount[currentRound.roundId] = 0;
        rejectionCount[currentRound.roundId] = 0;

        emit RoundStarted(currentRound.roundId, currentRound.phaseDeadline);
    }

    function advanceToSubmissionPhase() public {
        require(currentRound.phase == RoundPhase.TRAINING, "Not in training phase");
        require(block.timestamp >= currentRound.phaseDeadline, "Training phase not ended");

        currentRound.phase = RoundPhase.SUBMISSION;
        currentRound.phaseDeadline = block.timestamp + phaseDuration;
    }

    // MODEL SUBMISSION

    function submitModel(
        bytes32 _modelHash,
        string calldata _ipfsCid,
        uint256 _numExamples,
        uint loss,
        uint256 _accuracy
    ) public {
        require(currentRound.phase == RoundPhase.SUBMISSION, "Not in submission phase");
        require(block.timestamp <= currentRound.phaseDeadline, "Submission deadline passed");

        (uint256 clientId, bool found) = getClientIdByWallet(msg.sender);
        require(found, "Client not registered");
        require(clients[clientId].isActive, "Client not active");
        require(!submissions[currentRound.roundId][clientId].submitted, "Already submitted");

        submissions[currentRound.roundId][clientId] = ModelSubmission({
            modelHash: _modelHash,
            ipfsCid: _ipfsCid,
            numExamples: _numExamples,
            timestamp: block.timestamp,
            submitted: true,
            loss: loss,
            accuracy: _accuracy
        });

        currentRound.numSubmissions++;
        emit ModelSubmitted(currentRound.roundId, clientId, _modelHash, _ipfsCid);
    }

    // AGGREGATOR SELECTION

    function selectAggregator() public {
        require(currentRound.phase == RoundPhase.SUBMISSION, "Not in submission phase");
        require(block.timestamp >= currentRound.phaseDeadline, "Submission phase not ended");
        require(currentRound.numSubmissions >= minClientsPerRound, "Not enough submissions");

        uint256 totalTrust = 0;
        uint256[] memory eligibleClients = new uint256[](activeClientIds.length);
        uint256 eligibleCount = 0;

        for (uint256 i = 0; i < activeClientIds.length; i++) {
            uint256 cid = activeClientIds[i];
            if (
                submissions[currentRound.roundId][cid].submitted &&
                clients[cid].trust >= minTrustForAggregation
            ) {
                eligibleClients[eligibleCount] = cid;
                totalTrust += clients[cid].trust;
                eligibleCount++;
            }
        }

        if (eligibleCount == 0) {
            for (uint256 i = 0; i < activeClientIds.length; i++) {
                uint256 cid = activeClientIds[i];
                if (submissions[currentRound.roundId][cid].submitted) {
                    eligibleClients[eligibleCount] = cid;
                    totalTrust += clients[cid].trust;
                    eligibleCount++;
                }
            }
        }

        require(eligibleCount > 0, "No eligible aggregators");
        require(totalTrust > 0, "Total trust is zero");

        uint256 random = uint256(
            keccak256(abi.encodePacked(
                block.timestamp,
                block.number,
                blockhash(block.number - 1),
                msg.sender,
                currentRound.roundId,
                currentRound.numSubmissions,
                totalTrust
            ))
        ) % totalTrust;

        uint256 cumulative = 0;
        for (uint256 i = 0; i < eligibleCount; i++) {
            cumulative += clients[eligibleClients[i]].trust;
            if (random < cumulative) {
                currentRound.aggregatorId = eligibleClients[i];
                break;
            }
        }

        currentRound.phase = RoundPhase.AGGREGATION;
        currentRound.phaseDeadline = block.timestamp + phaseDuration;

        emit AggregatorSelected(currentRound.roundId, currentRound.aggregatorId);
    }

    // AGGREGATION SUBMISSION

    function submitAggregation(
        bytes32 _globalModelHash,
        string calldata _ipfsCid
    ) public {
        require(currentRound.phase == RoundPhase.AGGREGATION, "Not in aggregation phase");

        (uint256 clientId, bool found) = getClientIdByWallet(msg.sender);
        require(found, "Client not registered");
        require(clientId == currentRound.aggregatorId, "Not the aggregator");

        currentRound.globalModelHash = _globalModelHash;
        globalModelHashes[currentRound.roundId] = _globalModelHash;
        globalModelCID[currentRound.roundId] = _ipfsCid;

        currentRound.phase = RoundPhase.VALIDATION;
        currentRound.phaseDeadline = block.timestamp + phaseDuration;

        emit AggregationSubmitted(currentRound.roundId, _globalModelHash, _ipfsCid);
    }

    // VALIDATION

    function validateAggregation(
        bool _approved,
        uint256 _accuracy,
        uint256 _loss
    ) public {
        require(currentRound.phase == RoundPhase.VALIDATION, "Not in validation phase");

        (uint256 clientId, bool found) = getClientIdByWallet(msg.sender);
        require(found, "Client not registered");
        require(clients[clientId].registered && clients[clientId].isActive, "Not active client");
        require(clientId != currentRound.aggregatorId, "Aggregator cannot vote");
        require(submissions[currentRound.roundId][clientId].submitted, "Did not participate");
        require(!hasVoted[currentRound.roundId][clientId], "Already voted");

        hasVoted[currentRound.roundId][clientId] = true;
        validationVotes[currentRound.roundId][clientId] = _approved;
        clientAccuracy[currentRound.roundId][clientId] = _accuracy;
        clientLoss[currentRound.roundId][clientId] = _loss;
        voters.push(clientId);

        if (_approved) {
            approvalCount[currentRound.roundId]++;
        } else {
            rejectionCount[currentRound.roundId]++;
        }
    }

    // FINALIZATION

    function finalizeRound() public {
        require(currentRound.phase == RoundPhase.VALIDATION, "Not in validation phase");
        require(block.timestamp >= currentRound.phaseDeadline, "Validation phase not ended");

        uint256 roundId = currentRound.roundId;
        bool accepted = approvalCount[roundId] > rejectionCount[roundId];

        require(voters.length > 0, "No validators");


        uint256 sumAcc = 0;
        for (uint256 i = 0; i < voters.length; i++) {
            uint256 cid = voters[i];
            sumAcc += clientAccuracy[roundId][cid];
        }
        uint256 avgAcc = sumAcc / voters.length;

        // Aggiorna trust votanti tramite EMA
        for (uint256 i = 0; i < voters.length; i++) {
            uint256 cid = voters[i];
            bool alignedWithConsensus = validationVotes[roundId][cid] == accepted;
            _updateTrustEMA(
                cid,
                roundId,
                clientAccuracy[roundId][cid],
                clientLoss[roundId][cid],
                alignedWithConsensus,
                avgAcc
            );
        }

        // Penalità non-votanti
        for (uint256 i = 0; i < activeClientIds.length; i++) {
            uint256 cid = activeClientIds[i];
            if (
                submissions[roundId][cid].submitted &&
                !hasVoted[roundId][cid] &&
                cid != currentRound.aggregatorId
            ) {
                uint256 oldTrust = clients[cid].trust;
                uint256 newTrust = (oldTrust * 97) / 100;
                if (newTrust < 25) newTrust = 25;
                clients[cid].trust = newTrust;
                emit TrustUpdated(cid, oldTrust, newTrust);
            }
        }

        // Trust aggregatore
        uint256 agg = currentRound.aggregatorId;
        if (!accepted) {
            uint256 oldTrust = clients[agg].trust;
            uint256 newTrust = (emaAlpha * oldTrust) / 100;
            if (newTrust < 10) newTrust = 10;
            clients[agg].trust = newTrust;
            emit TrustUpdated(agg, oldTrust, newTrust);
        } else {
            uint256 oldTrust = clients[agg].trust;
            uint256 newTrust = oldTrust + 8;
            if (newTrust > 100) newTrust = 100;
            clients[agg].trust = newTrust;
            emit TrustUpdated(agg, oldTrust, newTrust);
        }

        _distributeRewards(roundId, accepted);

        currentRound.finalized = true;
        currentRound.phase = RoundPhase.COMPLETE;

        emit RoundFinalized(roundId, currentRound.globalModelHash);

        for (uint256 i = 0; i < voters.length; i++) {
            uint256 cid = voters[i];
            delete hasVoted[roundId][cid];
            delete validationVotes[roundId][cid];
            delete clientAccuracy[roundId][cid];
            delete clientLoss[roundId][cid];
        }
        delete voters;
    }

    // TRUST EMA

    function _computePerformanceScore(
        uint256 roundId,
        uint256 cid,
        uint256 acc,
        uint256 loss,
        bool alignedWithConsensus,
        uint256 avgAcc
    ) internal view returns (uint256) {
        int256 score = 0;

        if (alignedWithConsensus) {
            score += 40;
        } else {
            score -= 30;
        }

        if (avgAcc > 0 && acc >= avgAcc) {
            score += 30;
        } else if (avgAcc > 0 && acc * 10 < avgAcc * 4) {
            score -= 20;
        }

        uint256 contrib = clientContribution[roundId][cid];
        score += int256((contrib * 30) / 100);

        if (loss > 10000) {
            score -= 50;
        }

        if (score < 0) return 0;
        if (score > 100) return 100;
        return uint256(score);
    }

    function _updateTrustEMA(
        uint256 cid,
        uint256 roundId,
        uint256 acc,
        uint256 loss,
        bool alignedWithConsensus,
        uint256 avgAcc
    ) internal {
        uint256 oldTrust = clients[cid].trust;

        uint256 perfScore = _computePerformanceScore(
            roundId, cid, acc, loss, alignedWithConsensus, avgAcc
        );

        uint256 newTrust = (emaAlpha * oldTrust + (100 - emaAlpha) * perfScore) / 100;

        if (newTrust < 20) newTrust = 20;
        if (newTrust > 100) newTrust = 100;

        clients[cid].trust = newTrust;

        clients[cid].totalScore += perfScore;
        performanceScores[roundId][cid] = perfScore;

        emit TrustUpdated(cid, oldTrust, newTrust);
        emit PerformanceScored(roundId, cid, perfScore);
    }

    // TRUST MANAGEMENT

    function penalizeClient(
        uint256 cid,
        uint256 factor
    ) public onlyCurrentAggregator {
        require(clients[cid].registered, "Not registered");
        require(factor > 0 && factor < 100, "Invalid penalty factor");

        uint256 oldTrust = clients[cid].trust;
        uint256 newTrust = (oldTrust * (100 - factor)) / 100;
        if (newTrust < 10) newTrust = 10;
        clients[cid].trust = newTrust;
        emit TrustUpdated(cid, oldTrust, newTrust);
    }

    function rewardClient(
        uint256 cid,
        uint256 bonus
    ) public onlyCurrentAggregator {
        require(clients[cid].registered, "Not registered");
        require(bonus > 0 && bonus <= 20, "Invalid trust bonus");

        uint256 oldTrust = clients[cid].trust;
        uint256 newTrust = oldTrust + bonus;
        if (newTrust > 100) newTrust = 100;
        clients[cid].trust = newTrust;
        emit TrustUpdated(cid, oldTrust, newTrust);
    }

    function setContribution(
        uint256 roundId,
        uint256 cid,
        uint256 contrib
    ) public onlyCurrentAggregator {
        require(roundId == currentRound.roundId, "Invalid round");
        require(submissions[roundId][cid].submitted, "Client did not submit");
        require(!contributionSet[roundId][cid], "Contribution already set");

        if (contrib > 100) contrib = 100;

        clientContribution[roundId][cid] = contrib;
        contributionSet[roundId][cid] = true;
    }

    // REWARDS

    function _distributeRewards(
        uint256 _roundId,
        bool accepted
    ) internal {
        if (!accepted) return;

        uint256 baseReward = 50;

        for (uint256 i = 0; i < activeClientIds.length; i++) {
            uint256 cid = activeClientIds[i];

            if (submissions[_roundId][cid].submitted && clients[cid].trust >= 10) {
                uint256 acc = submissions[_roundId][cid].accuracy;
                if (acc > 100) acc = 100;

                uint256 trust = clients[cid].trust;
                uint256 accFactor = sqrt(acc * 100);
                uint256 trustFactor = sqrt(trust * 100);
                uint256 contrib = clientContribution[_roundId][cid];

                uint256 reward = baseReward;
                reward = (reward * accFactor) / 100;
                reward = (reward * trustFactor) / 100;
                reward = (reward * contrib) / 100;

                clients[cid].reward += reward;
                clients[cid].numUpdates++;
                token.mint(clients[cid].wallet, reward);
                emit RewardDistributed(cid, reward);
            }
        }

        if (accepted) {
            uint256 aggId = currentRound.aggregatorId;
            uint256 bonus = 5 + (clients[aggId].trust / 2);
            if (bonus > 20) bonus = 20;
            clients[aggId].reward += bonus;
            token.mint(clients[aggId].wallet, bonus);
        }
    }

    // VIEW FUNCTIONS

    function getClientIdByWallet(address _wallet)
        public view returns (uint256, bool)
    {
        if (!walletRegistered[_wallet]) return (0, false);
        return (walletToClientId[_wallet], true);
    }

    function getActiveClientCount() public view returns (uint256) {
        uint256 count = 0;
        for (uint256 i = 0; i < activeClientIds.length; i++) {
            if (clients[activeClientIds[i]].isActive) count++;
        }
        return count;
    }

    function getCurrentPhase() public view returns (RoundPhase) {
        return currentRound.phase;
    }

    function getRoundInfo() public view returns (
        uint256 roundId,
        RoundPhase phase,
        uint256 deadline,
        uint256 numSubmissions,
        uint256 aggregatorId
    ) {
        return (
            currentRound.roundId,
            currentRound.phase,
            currentRound.phaseDeadline,
            currentRound.numSubmissions,
            currentRound.aggregatorId
        );
    }

    function getSubmission(uint256 _roundId, uint256 _clientId)
        public view returns (
            bytes32 modelHash,
            string memory ipfsCid,
            uint256 numExamples,
            bool submitted,
            uint loss,
            uint accuracy
        )
    {
        ModelSubmission memory sub = submissions[_roundId][_clientId];
        return (
            sub.modelHash, sub.ipfsCid, sub.numExamples,
            sub.submitted, sub.loss, sub.accuracy
        );
    }

    function getGlobalModelCID(uint256 _roundId)
        public view returns (string memory)
    {
        return globalModelCID[_roundId];
    }

    function getGlobalModelHash(uint256 _roundId)
        public view returns (bytes32)
    {
        return globalModelHashes[_roundId];
    }

    function getTrust(uint256 _clientId) public view returns (uint256) {
        return clients[_clientId].trust;
    }

    function sqrt(uint256 x) internal pure returns (uint256) {
        if (x == 0) return 0;
        uint256 z = (x + 1) / 2;
        uint256 y = x;
        while (z < y) {
            y = z;
            z = (x / z + z) / 2;
        }
        return y;
    }
}
