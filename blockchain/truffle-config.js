module.exports = {
  networks: {
    development: {
      host: "127.0.0.1",
      port: 7545,        // oppure 8545 se CLI
      network_id: "*",
    },
  },

  compilers: {
    solc: {
      version: "0.8.19",
      settings: {
        optimizer: {
          enabled: true,
          runs: 200,
        },
      },
    },
  },
};