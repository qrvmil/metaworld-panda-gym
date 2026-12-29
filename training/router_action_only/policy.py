"""Frozen centroid calibration on action-query projection scores only."""
import numpy as np
import evaluate as ev
from router_repair.policy import ScoreCollector
from router_repair.scores import candidate_scores


def route_scores(streams, calibration):
    values = np.asarray(streams, dtype=np.float64)
    if values.shape != (5, 2) or not np.isfinite(values).all():
        raise ValueError('Expected five finite [action, visual] score pairs')
    return candidate_scores([values[:, 0]], 'centroid', calibration)[0]


class ActionOnlyRouter:
    # No task ID, state-bank identity or episode index reaches the decision.
    def __init__(self, bank, selection):
        self.bank = bank
        self.collector = ScoreCollector(bank)
        self.selection = selection
        assert bank.experts == selection['expert_order']

    def begin_episode(self, observation, prompt):
        bank = self.bank
        values = self.collector.collect(observation, prompt)
        scores = route_scores(values['streams'], self.selection['calibration'])
        index = int(scores.argmax())
        expert = bank.experts[index]
        bank._activate_mask(expert)
        bank._norm(expert)
        bank.selected = expert
        bank.action_head.expert_idx = index
        bank.action_head.model.use_router = False
        return {'selected_expert': expert, 'route_count': 1, 'mode': 'action-only-centroid',
                'scores': [{'expert': e, 'score': float(scores[i]),
                            'author_score': values['raw'][i],
                            'action_score': values['streams'][i][0],
                            'visual_score': values['streams'][i][1],
                            'observation_sha256': ev.digest(observation)}
                           for i, e in enumerate(bank.experts)],
                'observation_sha256': ev.digest(observation),
                'normalization_key': bank.cfg.unnorm_key}

    def actions(self, observation, prompt):
        return self.bank.actions(observation, prompt)
