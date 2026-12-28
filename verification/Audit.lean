import DIOL
import Lean.Util.CollectAxioms

/-!
# Import and axiom checks for the DIOL library

Check that the root module imports every Lean source under `DIOL/`.
Traverse the kernel dependencies of every declaration in the library,
including private lemmas. Share the visited set across declarations. Only
the standard axioms of propositional extensionality, choice and quotients
are permitted.
-/

open Lean

run_cmd do
  let env ← getEnv
  let some root := (← IO.FS.realPath (← getFileName)).parent
    | throwError "Cannot determine the package directory"
  let mut modules := 0
  for file in (← (root / "DIOL").walkDir) do
    if file.extension == some "lean" then
      let modName ← moduleNameOfFileName file (some root)
      unless env.header.moduleNames.contains modName do
        throwError "Module {modName} is missing from the import graph of DIOL.lean"
      modules := modules + 1
  if modules == 0 then
    throwError "No Lean sources found under DIOL/"
  let mut state : CollectAxioms.State := {}
  let mut count := 0
  for name in env.header.moduleNames, data in env.header.moduleData do
    if (`DIOL).isPrefixOf name then
      for decl in data.constNames do
        let (_, next) := ((CollectAxioms.collect decl).run env).run state
        state := next
        count := count + 1
  if count == 0 then
    throwError "No DIOL declarations found"
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for ax in state.axioms do
    unless allowed.contains ax do
      throwError "Unexpected axiom in DIOL dependencies: {ax}"
  logInfo m!"Checked {modules} source modules and {count} declarations. Axioms: {state.axioms}"
