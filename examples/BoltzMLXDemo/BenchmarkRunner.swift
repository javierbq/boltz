import BoltzMLX
import Darwin
import Foundation
import os

/// Headless on-device benchmark. When `Documents/bench/model` and
/// `Documents/bench/features` are present (pushed via `devicectl`), it runs one
/// prediction on launch and writes `Documents/bench/result.json` plus an os_log
/// line, so a physical-device run needs no document-picker interaction.
enum BenchmarkRunner {
  private static let log = Logger(subsystem: "com.accipiterbio.BoltzMLXDemo", category: "bench")

  static func runIfRequested() async {
    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    let benchDir = docs.appending(path: "bench")
    let modelDir = benchDir.appending(path: "model")
    let featureDir = benchDir.appending(path: "features")
    let fm = FileManager.default
    guard fm.fileExists(atPath: modelDir.path), fm.fileExists(atPath: featureDir.path) else {
      log.info("bench: no artifacts at \(benchDir.path, privacy: .public); skipping")
      return
    }
    do {
      let clock = ContinuousClock()
      let bundle = try FeatureBundle.load(from: featureDir)
      let start = clock.now
      let predictor = try BoltzPredictor(modelDirectory: modelDir)
      let footprintAfterLoad = physFootprintBytes()
      let result = try await predictor.predict(features: bundle)
      let elapsed = start.duration(to: clock.now)
      let elapsedSeconds =
        Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
      let snapshot = await predictor.memorySnapshot()
      let footprintAfterPredict = physFootprintBytes()
      let payload: [String: Any] = [
        "status": "ok",
        "device": deviceModel(),
        "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
        "tokens": bundle.metadata.tokenCount,
        "atoms": result.coordinates.count,
        "elapsed_seconds": elapsedSeconds,
        "mlx_peak_bytes": snapshot.peakMemory,
        "phys_footprint_after_load_bytes": Int(footprintAfterLoad),
        "phys_footprint_after_predict_bytes": Int(footprintAfterPredict),
      ]
      try write(payload, to: benchDir.appending(path: "result.json"))
      log.info("BENCH_RESULT \(json(payload), privacy: .public)")
    } catch {
      let payload: [String: Any] = ["status": "error", "message": error.localizedDescription]
      try? write(payload, to: benchDir.appending(path: "result.json"))
      log.error("bench failed: \(error.localizedDescription, privacy: .public)")
    }
  }

  private static func write(_ payload: [String: Any], to url: URL) throws {
    let data = try JSONSerialization.data(
      withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: url)
  }

  private static func json(_ payload: [String: Any]) -> String {
    guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
      let string = String(data: data, encoding: .utf8)
    else { return "{}" }
    return string
  }

  private static func physFootprintBytes() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return result == KERN_SUCCESS ? UInt64(info.phys_footprint) : 0
  }

  private static func deviceModel() -> String {
    var systemInfo = utsname()
    uname(&systemInfo)
    let mirror = Mirror(reflecting: systemInfo.machine)
    return mirror.children.compactMap { ($0.value as? Int8).flatMap { $0 == 0 ? nil : Character(UnicodeScalar(UInt8($0))) } }
      .map(String.init).joined()
  }
}
