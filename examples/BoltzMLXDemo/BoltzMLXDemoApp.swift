import SwiftUI

@main
struct BoltzMLXDemoApp: App {
  var body: some Scene {
    WindowGroup {
      PredictionView()
        .task {
          // Headless multi-size benchmark, only when explicitly automated
          // (BENCH_ALL env var passed via `devicectl process launch`); never
          // auto-runs in normal interactive use.
          if ProcessInfo.processInfo.environment["BENCH_ALL"] != nil {
            await BenchmarkRunner.runAll()
          }
        }
    }
  }
}
