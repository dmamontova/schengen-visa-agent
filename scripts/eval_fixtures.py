"""Local-only model failure fixture; never used by the production service."""

from schengen_agent.service import create_app as create_service


class ModelUnavailable:
    def complete(self, messages, tools):
        raise ConnectionError("Synthetic unavailable model")


def create_app():
    return create_service(provider_factory=lambda *args, **kwargs: ModelUnavailable())
