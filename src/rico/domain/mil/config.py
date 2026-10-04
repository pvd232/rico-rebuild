"""MIL model configuration and component compatibility rules."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configure query priors, response graphs, and program decoding."""

    initialization: str = 'response_only'
    program_fields: int = 1
    process_fallback: str = 'pooled'
    ag_context: str = 'bounded'
    loading_conditioner: str = 'off'
    program_enabled: bool = True
    heterograph_enabled: bool = True
    identity_encoder: str = 'prepared_family64'
    corum_annotation: str = 'off'
    graph_annotation: str = 'off'
    unified_width: int = 0
    interaction_bypass: str = 'off'
    proxy_mode: str = 'off'
    annotation_trainable: bool = True
    annotation_mode: str = 'graph'

    def validate(self, rank: int = 32) -> None:
        if self.annotation_mode not in ('graph','flat') or (self.annotation_mode=='flat' and not self.unified_width):
            raise ValueError('Flat annotation input requires the unified graph')
        if not self.annotation_trainable and not self.unified_width:
            raise ValueError('Frozen annotations require the unified biological graph')
        if self.proxy_mode not in ('off','fixed','learned'):
            raise ValueError('Unknown graph proxy mode')
        if self.proxy_mode != 'off' and (self.unified_width != 176 or self.interaction_bypass != 'off'):
            raise ValueError('Proxy experiment requires pure 176-wide unified student')
        if self.interaction_bypass not in ('off','zero','real'):
            raise ValueError('Unknown Interaction112 bypass')
        if self.interaction_bypass != 'off' and self.unified_width != 176:
            raise ValueError('Matched bypass experiment requires the 176-wide biological graph')
        if self.unified_width not in (0,64,176):
            raise ValueError('Unified width must be 64 or 176')
        if self.unified_width and (not self.heterograph_enabled or self.identity_encoder!='prepared_family64' or self.graph_annotation!='off' or self.corum_annotation!='off'):
            raise ValueError('Unified graph is an exclusive student architecture')
        if self.graph_annotation not in ('off','go','gene_family'):
            raise ValueError('Unknown typed graph annotation route')
        if self.graph_annotation != 'off' and (not self.heterograph_enabled or self.identity_encoder != 'prepared_family64'):
            raise ValueError('Isolated annotation transfer requires the prepared-identity response graph')
        if self.corum_annotation not in ('off','real'):
            raise ValueError('Unknown CORUM annotation route')
        if self.corum_annotation != 'off' and not self.heterograph_enabled:
            raise ValueError('CORUM annotation requires the response graph')
        if self.identity_encoder not in ('prepared_family64','biological','biological_shuffled'):
            raise ValueError('Unknown biological identity encoder')
        if self.initialization != 'response_only':
            raise ValueError('Only clean response_only initialization is supported')
        if self.program_fields not in (1,8,rank+1):
            raise ValueError('Program fields must be 1, 8 or aggregate plus the full program rank')
        if self.process_fallback not in ('pooled','evidence_shared'):
            raise ValueError('Unknown process fallback')
        if self.loading_conditioner not in ('off','zero','real','shuffled'):
            raise ValueError('Unknown loading conditioner')
        if self.ag_context not in ('bounded','affine','off'):
            raise ValueError('Unknown AG context interface')
