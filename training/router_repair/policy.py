"""Change selection only; reuse the frozen merged policy and private branches."""
import copy
from router_repair.scores import normalized_projection

class ScoreCollector:
    def __init__(self, bank):
        self.bank=bank;self.capture=None
        def capture(module,args,kwargs):
            idx=kwargs['expert_idx']
            self.capture=[normalized_projection(kwargs[key],module.gate[s].routers[idx])
                          for s,key in enumerate(('h_a','h_t'))]
        self.handle=bank.router_head.model.gate.register_forward_pre_hook(capture,with_kwargs=True)
    def collect(self, observation, prompt):
        raw=[];cosine=[];streams=[]
        with self.bank.torch.inference_mode():
            for expert in self.bank.experts:
                self.capture=None
                raw.append(self.bank._score(expert,copy.deepcopy(observation),prompt))
                if self.capture is None:raise RuntimeError('Missing router features')
                streams.append(self.capture);cosine.append(sum(self.capture)/2)
        return {'raw':raw,'cosine':cosine,'streams':streams}
