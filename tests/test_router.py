from app.message_router import MessageRouter
from app.models import IncomingMessage, MessageSource, StepType


def test_router_calc_path():
    router = MessageRouter()
    msg = IncomingMessage(source=MessageSource.user, content="/calc 1 + 2 * 3")
    plan = router.build_plan(msg)
    assert len(plan.steps) == 2
    assert plan.steps[0].step_type == StepType.tool
    assert plan.steps[0].tool_name == "calculator.eval"
    assert plan.steps[0].tool_args["expression"] == "1 + 2 * 3"


def test_router_llm_fallback():
    router = MessageRouter()
    msg = IncomingMessage(source=MessageSource.user, content="帮我总结一下今天的部署风险")
    plan = router.build_plan(msg)
    assert plan.steps[0].step_type == StepType.llm
    assert plan.steps[1].step_type == StepType.summary
