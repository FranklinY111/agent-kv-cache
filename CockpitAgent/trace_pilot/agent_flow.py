"""Stable role prompts and the next possible agent steps of the cockpit workflow."""

from dataclasses import dataclass


ROLE_SCOPE = {
    "climate": "温控、空调、车窗",
    "energy": "电量与续航",
    "navigation": "地点与导航",
    "media": "媒体",
    "contacts": "联系人",
    "coordination": "条件与多项请求",
    "general": "座舱通用请求",
}

SKILL_ROLES = {
    skill: role
    for role, skills in {
        "climate": ("TEMP_READ", "TEMP_SET", "TEMP_SYNC", "TEMP_REL", "TEMP_PREF", "AC_STATUS",
                    "WINDOW_READ", "WINDOW_SET", "WINDOW_SYNC"),
        "energy": ("SOC", "RANGE"),
        "navigation": ("NAV_STATUS", "LOCATION", "POI", "ROUTE", "NAV_START", "ROUTE_PREF"),
        "media": ("MEDIA_FIND", "MEDIA_CHOICE", "MEDIA_CONTROL"),
        "contacts": ("CONTACT_FIND", "PHONE_CALL"),
        "coordination": ("SOC_GUARD",),
    }.items()
    for skill in skills
}


@dataclass(frozen=True)
class AgentStep:
    agent: str
    system: str
    distances: dict[str, int]


def _role(skill_ids):
    roles = {SKILL_ROLES.get(skill, "general") for skill in skill_ids}
    return "coordination" if len(roles) > 1 else next(iter(roles), "general")


def router_step(base, candidates, allow_pair):
    possible = {_role((skill,)) for skill in candidates if skill not in ("CANCEL", "LIMIT")}
    if allow_pair and len({_role((skill,)) for skill in candidates}) > 1:
        possible.add("coordination")
    # A router can yield the empty selection, handled by the general agent.
    distances = {agent: 1 for agent in sorted(possible | {"general"})}
    distances["router"] = 0
    return AgentStep("router", base, distances)


def action_step(base, skill_ids, cards, include_guides):
    agent = _role(skill_ids)
    system = base + "\n职责范围 " + ROLE_SCOPE[agent]
    if include_guides and skill_ids:
        guides = [f"{cards[skill]['label']}：{cards[skill]['body']}" for skill in sorted(skill_ids)]
        system += "\n技能卡\n" + "\n".join(guides)
    # An unfinished action stays with its agent. A reroute or the next turn invokes the router.
    return AgentStep(agent, system, {agent: 0, "router": 1})
