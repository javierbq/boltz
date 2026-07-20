// swift-tools-version: 6.0

import PackageDescription

let package = Package(
  name: "BoltzMLX",
  platforms: [
    .macOS(.v14),
    .iOS(.v17),
  ],
  products: [
    .library(name: "BoltzMLX", targets: ["BoltzMLX"])
  ],
  dependencies: [
    .package(
      url: "https://github.com/ml-explore/mlx-swift.git",
      exact: "0.31.6"
    )
  ],
  targets: [
    .target(
      name: "BoltzMLX",
      dependencies: [
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
      ]
    ),
    .testTarget(
      name: "BoltzMLXTests",
      dependencies: [
        "BoltzMLX",
        .product(name: "MLX", package: "mlx-swift"),
      ],
      path: "tests/BoltzMLXTests"
    ),
  ]
)
