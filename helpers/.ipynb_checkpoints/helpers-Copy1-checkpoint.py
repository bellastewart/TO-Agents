import json
from autogen_agentchat.messages import ChatMessage


def save_checkpoint(team, path="checkpoint.json"):
    import json
    from autogen_agentchat.messages import ChatMessage

    with open(path, "w") as f:
        json.dump(
            [msg.model_dump() for msg in team.history],
            f,
            indent=2
        )


def load_checkpoint(team, path="checkpoint.json"):
    import json
    from autogen_agentchat.messages import ChatMessage

    with open(path) as f:
        data = json.load(f)

    team.history.clear()
    team.history.extend(ChatMessage(**m) for m in data)


