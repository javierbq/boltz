import SwiftUI

@main
struct BoltzMLXDemoApp: App {
  var body: some Scene {
    WindowGroup {
      PredictionView()
        .task { await BenchmarkRunner.runIfRequested() }
    }
  }
}
