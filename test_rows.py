from panel import *
import tempfile
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    x=as32(np.arange(5000,dtype=np.float32))
    y=as32(np.random.default_rng(17).normal(size=5000).astype('f4'))
    y[0]=np.nextafter(np.float32(0),np.float32(1))
    a=root/'rows'; b=root/'claims'
    a.write_bytes(b''.join(x.tobytes()+w.tobytes() for w in [x,-x,y]))
    q=bin_score(x,y)
    b.write_text(f'{UNIT}\n{-UNIT}\n{q}\n')
    replay(a,b,3)
    print('verified positive, negative and random FP32 including subnormal')
    b.write_text(f'{UNIT}\n{-UNIT}\n{q+1}\n')
    try: replay(a,b,3)
    except ValueError as e:
        if 'rejected at row 2' not in str(e):raise
        print('rejected one-unit substitution')
    else:raise RuntimeError('accepted wrong bin')
