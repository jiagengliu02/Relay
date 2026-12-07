"""Diagnose a CARLA evaluation: scene -> what should have been done -> failure events -> clusters.

The step between "evaluate library v_k in CARLA" and "investigate failures in the proxy".  A coding
model (Claude, through the local ``claude`` CLI) investigates each episode with read-only tools and
the evidence helpers of :mod:`relay.diagnose.evidence`, and returns a report plus structured failure
events; a second call groups the events of all episodes into clusters.  Every call is recorded
(prompt hash, model, CLI version, transcript) next to its output.
"""
