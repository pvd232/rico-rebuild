"""Response-context query encoder for the MIL regulatory graph."""

from rico.domain.mil.graph_encoder import RegulatoryGraphEncoder


class ResponseContextEncoder(RegulatoryGraphEncoder):
    def forward(self, identity, graph):
        hidden = self.preactivation(identity, graph)
        for layer in list(self.student.body)[1:]:
            hidden = layer(hidden)
        return self.student.project(hidden)
