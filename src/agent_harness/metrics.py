from opentelemetry import metrics

meter = metrics.get_meter("agent_harness")

run_counter = meter.create_counter(
	name = "agent.runs",
	unit = "1",
	description = "Number of agent run attempts."
)


run_duration = meter.create_histogram(
	name = "agent.run.duration",
	unit = "s",
	description = "Elapsed agent run time."
)


model_counter = meter.create_counter(
	name = "agent.model.calls",
	unit = "1",
)


tool_counter = meter.create_counter(
	name = "agent.tool.calls",
	unit = "1",
)
