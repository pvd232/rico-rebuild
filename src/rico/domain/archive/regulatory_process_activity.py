"""Joint process input that retains the complete resident AG regulatory core.

Processes and the AG graph meet in the shared prediction hidden state. This is
not a claim that process-to-TF mechanistic bridges have been constructed.
"""
import torch

from rico.domain.resident_regulatory_graph import ResidentTypedRegulatoryCore


class RegulatoryProcessCore(ResidentTypedRegulatoryCore):
    @classmethod
    def attach(cls, core, activity, root_to_row):
        if not isinstance(core, ResidentTypedRegulatoryCore):
            raise TypeError('AG/process integration requires the resident typed regulatory core')
        core.__class__ = cls
        core.process_activity = activity
        core.process_enabled = activity is not None
        core.register_buffer('process_root_to_row', root_to_row, persistent=False)
        return core

    def preactivation(self, identity, graph):
        hidden = super().preactivation(identity, graph)
        if self.process_enabled:
            hidden = hidden + self.process_activity(self.process_root_to_row[graph['roots']])
        return hidden

    @torch.no_grad()
    def constrain(self):
        super().constrain()
        if self.process_activity is not None:
            self.process_activity.constrain()
