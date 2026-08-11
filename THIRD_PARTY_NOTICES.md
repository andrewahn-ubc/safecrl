# Third-party notices

SIR-Bench implements PPO directly from the equations in Schulman et al. and
uses the public CleanRL PPO implementation as a behavioral reference. No
CleanRL source file is copied and CleanRL is not a runtime dependency.

The Lagrangian update follows the standard primal-dual formulation represented
in OpenAI Safety Starter Agents and OmniSafe. Online EWC follows the diagonal
online-EWC formulation. Replay uses bounded reservoir sampling and policy/value
distillation inspired by CLEAR, without putting historical actions into PPO's
on-policy importance ratio.

See `README.md` for links and the distinction between reproductions and
task-agnostic adaptations.

