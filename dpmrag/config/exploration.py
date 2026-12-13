from dataclasses import dataclass


@dataclass(frozen=True)
class ExplorationSettings:
    """Separate hop limits, path budgets, and entity anchoring parameters."""

    topk: int = 5
    hop: int = 4
    long_hop: int = 6
    candidate_limit: int = 50
    intermediate_limit: int = 20
    entity_match_topk: int = 1
    score_batch_size: int = 20
    long_path_score_threshold: int = 5
    long_path_score_bonus: float = 10
    memory_depth: int = 2
    reflection_retries: int = 1
    score_retries: int = 3
    short_plan_hops: int = 1
    node_text_topk: int = 3
    first_node_weight: float = 2.0

    @classmethod
    def from_mapping(cls, values):
        settings = cls(
            **{
                name: values[name]
                for name in cls.__dataclass_fields__
                if name in values
            }
        )
        for name in cls.__dataclass_fields__:
            value = getattr(settings, name)
            if name in {"long_path_score_bonus", "first_node_weight"}:
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"{name} must be numeric")
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if settings.long_hop < settings.hop:
            raise ValueError("long_hop must not be smaller than hop")
        return settings

    def effective_hop(self, planned_path):
        """Count logical hops in alternating entity and relation planning paths."""
        planned_hops = max(0, (len(planned_path) - 1) // 2)
        return self.long_hop if planned_hops > self.hop else self.hop

    def cooccurrence_limit(self, planned_path=()):
        # Maximum length of the meeting node neighborhood path.
        return 2 * self.effective_hop(planned_path) + 2

    @property
    def branch_topk(self):
        return (self.topk + 1) // 2


def select_key_matches(matches, key_entities, entity_count):
    """Keep at most half of the query entities, rounded down."""
    limit = entity_count // 2
    if limit < 1:
        return {}
    selected = {key: matches[key] for key in key_entities if matches.get(key)}
    if not selected:
        selected = {key: value for key, value in matches.items() if value}
    return dict(list(selected.items())[:limit])
