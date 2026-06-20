const FLToken = artifacts.require("FLToken");
const DecentralizedFL = artifacts.require("DecentralizedFL");

module.exports = async function (deployer, network, accounts) {
  await deployer.deploy(FLToken);
  const tokenInstance = await FLToken.deployed();

  await deployer.deploy(DecentralizedFL, tokenInstance.address);
  const flInstance = await DecentralizedFL.deployed();

  await tokenInstance.transferOwnership(flInstance.address);

  console.log("FLToken deployed at:", tokenInstance.address);
  console.log("DecentralizedFL deployed at:", flInstance.address);
};