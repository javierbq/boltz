import Foundation

/// Sampling controls shared by the macOS and iOS runtimes.
public struct BoltzPredictionOptions: Sendable, Equatable {
  public var recyclingSteps: Int
  public var diffusionSteps: Int
  public var seed: UInt64

  public init(recyclingSteps: Int = 0, diffusionSteps: Int = 20, seed: UInt64 = 0) {
    self.recyclingSteps = recyclingSteps
    self.diffusionSteps = diffusionSteps
    self.seed = seed
  }
}

/// Allocation limits applied before pairwise tensors are constructed.
public struct BoltzInputLimits: Sendable, Equatable {
  public var maximumTokens: Int
  public var maximumAtoms: Int
  public var maximumMSADepth: Int

  public init(maximumTokens: Int, maximumAtoms: Int, maximumMSADepth: Int) {
    self.maximumTokens = maximumTokens
    self.maximumAtoms = maximumAtoms
    self.maximumMSADepth = maximumMSADepth
  }
}

/// Unpadded atom coordinates returned by the structure-only model.
public struct BoltzStructure: Sendable, Equatable {
  public let coordinates: [SIMD3<Float>]
  public let atomMask: [Bool]

  public init(coordinates: [SIMD3<Float>], atomMask: [Bool]) {
    self.coordinates = coordinates
    self.atomMask = atomMask
  }
}
