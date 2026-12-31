"""Model-free checks of completion masking and compact causal loss; no downloads."""
import unittest,importlib.util
HAS=torch_available=importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
@unittest.skipUnless(HAS,"Install train dependencies")
class TrainingTests(unittest.TestCase):
    def test_masking_and_padding(self):
        import torch
        from schematune.model import batchify,prepare_example
        from schematune.data import Example
        class Tok:
            def apply_chat_template(self,m,**kw):return [1,2,3] if kw["add_generation_prompt"] else [1,2,3,4,5]
        e=prepare_example(Tok(),Example("1","train","a","q",["h"],["text"],"sql"),6)
        self.assertEqual(e["labels"],[-100,-100,-100,4,5])
        b=batchify(torch,[e,{"input_ids":[1,2],"labels":[-100,2]}],0,"cpu")
        self.assertEqual(b["attention_mask"][1].tolist(),[1,1,0,0,0]);self.assertEqual(b["labels"][1].tolist(),[-100,2,-100,-100,-100])
    def test_compact_loss_equivalence_and_grad(self):
        import torch
        import torch.nn.functional as F
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from schematune.model import supervised_loss
        torch.set_num_threads(1);torch.manual_seed(1)
        m=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32)).eval()
        ids=torch.tensor([[1,2,3,4,5]]);labels=torch.tensor([[-100,-100,-100,4,5]]);batch={"input_ids":ids,"attention_mask":torch.ones_like(ids),"labels":labels}
        l,n=supervised_loss(m,batch);dense=m(input_ids=ids,attention_mask=batch["attention_mask"],use_cache=False).logits[:,:-1,:]
        ref=F.cross_entropy(dense.reshape(-1,64),labels[:,1:].reshape(-1),ignore_index=-100)
        self.assertEqual(n,2);self.assertTrue(torch.allclose(l,ref,atol=1e-6));l.backward();self.assertIsNotNone(m.lm_head.weight.grad)
if __name__=="__main__":unittest.main()
