from score import raw, result, eight, root, np, json
v=raw['match_RW']-raw['M']
b=np.random.default_rng(1221).integers(len(v),size=(20000,len(v)),dtype=np.int32)
result['paired']['match_RW-M']={'delta':float(v.mean()),'eight':float(v[eight].mean()),'win':float((v>0).mean()),'ci':np.quantile(v[b].mean(1),[.025,.975]).tolist()}
(root/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
