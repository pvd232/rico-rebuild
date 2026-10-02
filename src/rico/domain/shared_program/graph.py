"""Active resident response graph, with explicit query projection."""
from rico.domain.resident_regulatory_graph import ResidentTypedRegulatoryCore


class ResponseContextEncoder(ResidentTypedRegulatoryCore):
    def forward(self, identity, graph):
        if not self.heterograph_enabled:
            return self.student(identity)
        hidden = self.preactivation(identity, graph)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        return self.student.project(hidden)
