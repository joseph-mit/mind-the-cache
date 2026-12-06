"""CPU regression checks; no CUDA, Triton, or pretrained weights needed."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import mind_the_cache.benchmarks.readers_summary as s


class TestSummary(unittest.TestCase):
    def scopes(self, impl, calls=1):
        return {name: {'calls': calls, 'total_ms': 4.0} for name in s.EXPECTED[impl]}

    def test_separate_and_fused_components(self):
        result = s.component_trial(self.scopes('projection_separate'), 'projection_separate', 2)
        self.assertEqual(result['separate_projection_ms_per_image'], 4)
        self.assertEqual(result['attention_only_ms_per_image'], 2)
        self.assertEqual(result['projection_attention_cache_ms_per_image'], 8)
        self.assertNotIn('fused_projection_attention_ms_per_image', result)
        result = s.component_trial(self.scopes('fused_query'), 'fused_query', 2)
        self.assertEqual(result['fused_projection_attention_ms_per_image'], 2)
        self.assertNotIn('separate_projection_ms_per_image', result)
        self.assertNotIn('cache_write_ms_per_image', result)

    def test_missing_invalid_and_unexpected_scope(self):
        for mode in ('missing','nan','count','extra'):
            d=self.scopes('contiguous')
            k=s.EXPECTED['contiguous'][0]
            if mode=='missing': del d[k]
            elif mode=='nan': d[k]['total_ms']=math.nan
            elif mode=='count': d[k]['calls']=2
            else: d[s.FUSED[0]]={'calls':1,'total_ms':1}
            with self.assertRaises(ValueError): s.component_trial(d,'contiguous',1,calls=1)

    def test_full_matrix_integrity(self):
        d=dict(complete=True,batches=[1],readers=['contiguous'],expected_repeats=2,
               expected_component_repeats=1,
               rows=[dict(batch=1,impl='contiguous',block=i,ms_per_image=3) for i in range(2)],
               component_rows=[dict(batch=1,impl='contiguous',block=0,scopes=self.scopes('contiguous'))])
        g,c=s.group_full(d);self.assertEqual(g[1,'contiguous'],[3,3])
        d['complete']=False
        with self.assertRaises(ValueError): s.group_full(d)
        d['complete']=True;d['rows'].append(d['rows'][0])
        with self.assertRaises(ValueError): s.group_full(d)

    def test_ncu_units_and_missing_counters(self):
        fields=['ID','Kernel Name','Process ID','Context','Stream','Metric Name','Metric Unit','Metric Value']
        units=['byte','Kbyte','sector','sector','register/thread']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'ncu.csv'
            def emit(n, duplicate=False):
                with path.open('w',newline='') as f:
                    w=csv.writer(f,quoting=csv.QUOTE_ALL);w.writerow(fields)
                    for i,(metric,unit) in enumerate(zip(s.CORE,units)):
                        if i<n: w.writerow(['0','test','1','1','1',metric,unit,'10'])
                    if duplicate: w.writerow(['0','test','1','1','1',next(iter(s.CORE)),units[0],'10'])
            emit(5); m=next(iter(s.parse_ncu(path,list(s.CORE)).values()))
            self.assertEqual(m['dram_write'],10000);self.assertEqual(m['l2_read'],320)
            with self.assertRaises(ValueError): s.parse_ncu(path,list(s.CORE)+list(s.OPTIONAL))
            emit(4)
            with self.assertRaises(ValueError): s.parse_ncu(path)
            emit(5,True)
            with self.assertRaises(ValueError): s.parse_ncu(path)
        with self.assertRaises(ValueError): s.metric_value('dram_read','byte','N/A')
        with self.assertRaises(ValueError): s.metric_value('dram_read','sector','1')

    def test_query_tile_mapping_all_supported_shapes(self):
        # Mirror the kernel's in-place query-only projection: the projection tile has the full
        # M rows, query rows are projected where they sit, context rows are masked off and then
        # replaced by the external projection. Checks row bookkeeping only, not Triton or rounding.
        pow2=lambda x: max(16,1<<(x-1).bit_length())
        for nc in range(1,64):
            for nq in range(1,65-nc):
                n=nc+nq; m=pow2(n); p=m
                projected=[r if nc<=r<n else None for r in range(p)]      # row_ok mask
                merged=[('ctx',r) if r<nc else ('qry',projected[r]) for r in range(m)]
                self.assertEqual([x for _,x in merged[:n]],list(range(n)))
                self.assertTrue(all(kind=='ctx' for kind,_ in merged[:nc]))
                self.assertTrue(all(kind=='qry' and x==r for r,(kind,x) in enumerate(merged[:n]) if r>=nc))


if __name__=='__main__': unittest.main()
