// RUN: circt-opt %s -split-input-file -verify-diagnostics

module {
  // expected-error @+1 {{requires nonnegative identities and a positive width}}
  "intention.bridge_read"() {storage = -1 : i64, op = 0 : i64, width = 8 : i64} : () -> ()
}

// -----

module {
  // expected-error @+1 {{requires nonnegative identities and a positive width}}
  "intention.bridge_read_field"() {storage = 0 : i64, op = 0 : i64, width = 0 : i64} : () -> ()
}

// -----

module {
  // expected-error @+1 {{requires a nonnegative identity and positive read widths}}
  "intention.bridge_batch"() {storage = 0 : i64, widths = array<i64>} : () -> ()
}

// -----

module {
  // expected-error @+1 {{requires nonnegative identities and positive widths}}
  "intention.bridge_query"() {storage = 0 : i64, op = 0 : i64, function = 0 : i64,
    parameters = array<i64: -8>, results = array<i64: 8>, overflow = false} : () -> ()
}

// -----

module {
  // expected-error @+1 {{contains an invalid or duplicate cycle port}}
  "intention.bridge_cycle"() {storage = 0 : i64,
    ports = [{name = "reset", width = 1 : i64}, {name = "reset", width = 1 : i64}],
    guards = ["reset"]} : () -> ()
}

// -----

module {
  // expected-error @+1 {{contains an invalid cycle guard}}
  "intention.bridge_cycle"() {storage = 0 : i64,
    ports = [{name = "reset", width = 1 : i64}, {name = "data", width = 8 : i64}],
    guards = ["data"]} : () -> ()
}

// -----

module {
  // expected-error @+1 {{requires reset as its first one-bit port}}
  "intention.bridge_cycle"() {storage = 0 : i64,
    ports = [{name = "reset", width = 2 : i64}], guards = []} : () -> ()
}
