"""Full CORUM membership context from the pinned BioPAX gzip source.

Uses the recorded producer's RDF traversal rather than assuming tabular CORUM.
Shared protein accessions are excluded instead of choosing an arbitrary gene.
"""
from __future__ import annotations
import gzip,json,re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import scipy.sparse as sp
from rico.experiments import asymmetric_family64_oof as base


def build(store,registry,ids,out):
    path=store.get('download_corum_complexes','source')
    docs=json.loads(store.get('download_hgnc_complete_set','source').read_text())['response']['docs']
    accessions=defaultdict(set)
    for d in docs:
        if d.get('status','Approved')!='Approved':continue
        for accession in d.get('uniprot_ids',[]):accessions[str(accession)].add(str(d['hgnc_id']))
    lookup={str(h):i for i,h in enumerate(ids)}
    resolved={a:lookup[next(iter(h))] for a,h in accessions.items() if len(h)==1 and next(iter(h)) in lookup}
    root=ET.fromstring(gzip.decompress(path.read_bytes()))
    rdf='{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
    elements={}
    for e in root.iter():
        ident=e.attrib.get(rdf+'ID') or e.attrib.get(rdf+'about')
        if ident:elements[ident.removeprefix('#')]=e
    pattern=re.compile(r'(?<![A-Z0-9])([A-Z0-9]{6,10})(?![A-Z0-9])')
    direct={};refs={}
    for name,e in elements.items():
        direct[name]={resolved[a] for a in pattern.findall(ET.tostring(e,encoding='unicode')) if a in resolved}
        refs[name]={v.removeprefix('#') for child in e.iter() if (v:=child.attrib.get(rdf+'resource')) is not None}
    memberships=[];identities=[]
    for name,e in sorted(elements.items()):
        if e.tag.rsplit('}',1)[-1]!='Complex':continue
        visited=set();todo=[name];members=set()
        while todo:
            node=todo.pop()
            if node in visited:continue
            visited.add(node);members.update(direct.get(node,()))
            todo.extend(refs.get(node,()))
        if 2<=len(members)<=200:
            memberships.append(sorted(members));identities.append(name)
    if not memberships:raise ValueError('no CORUM BioPAX complexes resolved')
    rr=[r for rows in memberships for r in rows];cc=[c for c,rows in enumerate(memberships) for _ in rows]
    incidence=sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(ids),len(memberships)))
    sp.save_npz(out/'complex_incidence.npz',incidence)
    np.savez_compressed(out/'complex_axis.npz',complex_ids=np.asarray(identities),hgnc_ids=ids)
    size=np.asarray(incidence.sum(0)).ravel()
    receipt={'source_sha256':base.sha(path),'schema':'CORUM BioPAX RDF gzip','complexes':len(memberships),
      'memberships':len(rr),'minimum_members':2,'maximum_members':200,
      'ambiguous_accessions_excluded':sum(len(v)>1 for v in accessions.values()),
      'mapping':'approved HGNC globally unique UniProt accessions; RDF reference traversal',
      'incidence_sha256':base.sha(out/'complex_incidence.npz')}
    base.save_json(out/'complex_receipt.json',receipt)
    return incidence@sp.diags(1/size)@incidence.T,receipt
