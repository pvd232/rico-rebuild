"""Response-context encoder with query projection and annotation branches."""
from rico.domain.mil.graph_encoder import RegulatoryGraphEncoder
from contextlib import contextmanager
import torch


class ResponseContextEncoder(RegulatoryGraphEncoder):
    def graph_parameters(self):
        parameters = super().graph_parameters()
        if hasattr(self,'unified'):
            parameters += list(self.unified.parameters())+list(self.prior_to_response.parameters())
        if hasattr(self, 'proxy_head'):
            parameters += list(self.proxy_head.parameters())
        if hasattr(self, 'corum_annotation'):
            parameters += list(self.corum_annotation.parameters())
        if hasattr(self, 'typed_annotation'):
            parameters += list(self.typed_annotation.parameters())
        return parameters

    @contextmanager
    def reuse_evidence(self):
        with super().reuse_evidence():
            if hasattr(self, 'corum_annotation'):
                self._corum_messages = self.corum_annotation()
            if hasattr(self, 'typed_annotation'):
                self._typed_messages = self.typed_annotation()
            try:
                yield
            finally:
                if hasattr(self, '_corum_messages'):
                    del self._corum_messages
                if hasattr(self, '_typed_messages'):
                    del self._typed_messages

    def all_evidence(self):
        if hasattr(self,'_unified_evidence'):
            return self._unified_evidence
        return super().all_evidence()

    def encode_neighborhood(self, pack, encoded, gates):
        if hasattr(self,'unified'):
            if not hasattr(self,'_unified_genes'):raise RuntimeError('Unified biological state missing')
            messages=self._unified_messages
            pack=dict(pack,seed=pack['seed']+messages[pack['nodes'].clamp_max(self.episode.gene_count)])
        if hasattr(self, 'typed_annotation'):
            messages = (self._typed_messages if hasattr(self, '_typed_messages')
                        else self.typed_annotation())
            pack = dict(pack, seed=pack['seed'] + messages[pack['nodes'].clamp_max(self.episode.gene_count)])
        if hasattr(self, 'corum_annotation'):
            messages = (self._corum_messages if hasattr(self, '_corum_messages')
                        else self.corum_annotation())
            nodes = pack['nodes']
            # The extra final row is an exact zero for every regulatory region.
            message = messages[nodes.clamp_max(self.episode.gene_count)]
            pack = dict(pack, seed=pack['seed'] + message)
        return super().encode_neighborhood(pack, encoded, gates)

    def forward(self, identity, graph):
        if not self.heterograph_enabled:
            return self.student(identity)
        hidden = self.preactivation(identity, graph)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        return self.student.project(hidden)
