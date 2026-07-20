import Foundation
import MLX
import XCTest

@testable import BoltzMLX

final class ArtifactTests: XCTestCase {
  func testRejectsUnknownSchemaBeforeLoadingTensors() throws {
    let directory = try makeDirectory()
    try write(
      """
      {
        "artifact_kind": "model",
        "schema_version": 99,
        "source_checkpoint_sha256": null,
        "source_commit": "commit",
        "source_revision": "v2.2.1",
        "tensors": []
      }
      """,
      to: directory.appending(path: "manifest.json")
    )

    XCTAssertThrowsError(try BoltzArtifact.load(from: directory)) { error in
      XCTAssertEqual(
        error as? BoltzError,
        .unsupportedSchema(found: 99, supported: 1)
      )
    }
  }

  func testLoadsAValidModelArtifact() throws {
    let directory = try makeDirectory()
    try MLX.save(
      arrays: ["trunk.s_init.weight": MLX.ones([2, 2])],
      url: directory.appending(path: "model.safetensors")
    )
    try write(
      manifest(
        kind: "model",
        tensors: [
          tensor(
            name: "trunk.s_init.weight",
            shape: [2, 2],
            dtype: "float32",
            shard: "model.safetensors"
          )
        ]
      ),
      to: directory.appending(path: "manifest.json")
    )

    let artifact = try BoltzArtifact.load(from: directory)

    XCTAssertEqual(artifact.manifest.sourceRevision, "v2.2.1")
    XCTAssertEqual(artifact.arrays["trunk.s_init.weight"]?.shape, [2, 2])
  }

  func testRejectsTensorShapeMismatch() throws {
    let directory = try makeDirectory()
    try MLX.save(
      arrays: ["weight": MLX.ones([2, 3])],
      url: directory.appending(path: "model.safetensors")
    )
    try write(
      manifest(
        kind: "model",
        tensors: [
          tensor(
            name: "weight",
            shape: [2, 2],
            dtype: "float32",
            shard: "model.safetensors"
          )
        ]
      ),
      to: directory.appending(path: "manifest.json")
    )

    XCTAssertThrowsError(try BoltzArtifact.load(from: directory)) { error in
      XCTAssertEqual(
        error as? BoltzError,
        .tensorShapeMismatch(
          name: "weight",
          expected: [2, 2],
          actual: [2, 3]
        )
      )
    }
  }

  func testFeatureBundleLoadsMetadataAndArrays() throws {
    let directory = try makeDirectory()
    try MLX.save(
      arrays: ["token_pad_mask": MLX.ones([1, 2], type: Bool.self)],
      url: directory.appending(path: "features.safetensors")
    )
    try write(
      manifest(
        kind: "features",
        tensors: [
          tensor(
            name: "token_pad_mask",
            shape: [1, 2],
            dtype: "bool",
            shard: "features.safetensors"
          )
        ]
      ),
      to: directory.appending(path: "manifest.json")
    )
    try write(
      """
      {
        "atom_count": 4,
        "msa_depth": 3,
        "sample_id": "tiny",
        "schema_version": 1,
        "token_count": 2
      }
      """,
      to: directory.appending(path: "metadata.json")
    )

    let bundle = try FeatureBundle.load(from: directory)

    XCTAssertEqual(bundle.metadata.sampleID, "tiny")
    XCTAssertEqual(bundle.metadata.tokenCount, 2)
    XCTAssertEqual(bundle.arrays["token_pad_mask"]?.shape, [1, 2])
  }

  private func makeDirectory() throws -> URL {
    let directory = FileManager.default.temporaryDirectory
      .appending(path: UUID().uuidString, directoryHint: .isDirectory)
    try FileManager.default.createDirectory(
      at: directory,
      withIntermediateDirectories: true
    )
    addTeardownBlock {
      try? FileManager.default.removeItem(at: directory)
    }
    return directory
  }

  private func write(_ value: String, to url: URL) throws {
    try value.data(using: .utf8)!.write(to: url)
  }

  private func manifest(kind: String, tensors: [String]) -> String {
    """
    {
      "artifact_kind": "\(kind)",
      "quantization": null,
      "schema_version": 1,
      "source_checkpoint_sha256": null,
      "source_commit": "cb04aeccdd480fd4db707f0bbafde538397fa2ac",
      "source_revision": "v2.2.1",
      "tensors": [\(tensors.joined(separator: ","))]
    }
    """
  }

  private func tensor(
    name: String,
    shape: [Int],
    dtype: String,
    shard: String
  ) -> String {
    """
    {
      "dtype": "\(dtype)",
      "logical_shape": null,
      "name": "\(name)",
      "physical_shape": null,
      "shape": \(shape),
      "shard": "\(shard)"
    }
    """
  }
}
