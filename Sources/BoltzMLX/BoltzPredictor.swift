import Foundation
import MLX

/// Serializes access to the large native MLX graph and its mutable memory policy.
public actor BoltzPredictor {
  private let trunk: BoltzTrunk
  private let conditioning: DiffusionConditioning
  private let diffusion: AtomDiffusion
  private let memoryPlanner: MemoryPlanner

  public init(
    modelDirectory: URL,
    memoryPlanner: MemoryPlanner = MemoryPlanner()
  ) throws {
    let artifact = try BoltzArtifact.load(from: modelDirectory)
    guard let configuration = artifact.configuration else {
      throw BoltzError.missingFile(modelDirectory.appending(path: "config.json").path)
    }
    let weights = BoltzWeightStore(artifact: artifact)
    self.trunk = try weights.trunk()
    self.conditioning = try weights.diffusionConditioning(configuration: configuration)
    self.diffusion = try weights.atomDiffusion(configuration: configuration)
    self.memoryPlanner = memoryPlanner
  }

  public func predict(
    features: FeatureBundle,
    options: BoltzPredictionOptions = BoltzPredictionOptions()
  ) async throws -> BoltzStructure {
    try memoryPlanner.validate(metadata: features.metadata)
    memoryPlanner.apply()
    try Task.checkCancellation()
    let trunkOutput = try trunk(
      features: features.arrays,
      recyclingSteps: options.recyclingSteps
    )
    try Task.checkCancellation()
    let diffusionConditioning = try conditioning(
      trunk: trunkOutput,
      features: features.arrays
    )
    let coordinates = try diffusion.sample(
      trunk: trunkOutput,
      features: features.arrays,
      conditioning: diffusionConditioning,
      steps: options.diffusionSteps,
      seed: options.seed
    )
    return try structure(
      coordinates: coordinates,
      atomMask: requireFeature("atom_pad_mask", from: features.arrays)
    )
  }

  public func memorySnapshot() -> Memory.Snapshot {
    Memory.snapshot()
  }

  /// Resets the MLX peak-memory high-water mark so a subsequent prediction can be
  /// measured independently (used by the multi-size on-device benchmark).
  public func resetPeakMemory() {
    GPU.resetPeakMemory()
  }

  private func structure(
    coordinates: MLXArray,
    atomMask: MLXArray
  ) throws -> BoltzStructure {
    let firstSample = coordinates[0].asType(.float32)
    let mask = atomMask[0].asType(.bool)
    MLX.eval(firstSample, mask)
    let coordinateValues = firstSample.asArray(Float.self)
    let maskValues = mask.asArray(Bool.self)
    guard coordinateValues.count == maskValues.count * 3 else {
      throw BoltzError.tensorShapeMismatch(
        name: "sample_atom_coords",
        expected: [maskValues.count, 3],
        actual: firstSample.shape
      )
    }
    var unpadded: [SIMD3<Float>] = []
    unpadded.reserveCapacity(maskValues.filter { $0 }.count)
    for (index, included) in maskValues.enumerated() where included {
      unpadded.append(
        SIMD3(
          coordinateValues[index * 3],
          coordinateValues[index * 3 + 1],
          coordinateValues[index * 3 + 2]
        )
      )
    }
    return BoltzStructure(
      coordinates: unpadded,
      atomMask: Array(repeating: true, count: unpadded.count)
    )
  }
}
