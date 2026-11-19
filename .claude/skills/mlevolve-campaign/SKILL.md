---
name: mlevolve-campaign
description: Start, inspect, pause, resume, or steer a persistent MLEvolve research campaign from Claude Code. Use when the user asks for autonomous ML experiments or hands off a campaign from Codex.
---

Use the `mlevolve-campaign` MCP tools. Discover registered projects and executors with
`projects`. Read the project's baseline and metric before starting a campaign.
Use one stable request ID for a start request and reuse it if the response was lost.
Pass the user's goal and any explicitly selected model routes. Return the campaign ID.

For a handoff, use `list` and `status`. Report the best verified metric on the named
split, the rationale for the latest decision, and any work in progress. Use `steer`
for a correction or a future routing change. `pause` drains existing jobs and stops
new dispatches. Use `resume` to continue a paused or resolved blocked campaign.

The setup, project registry and artifact contract are documented in the repository README.
