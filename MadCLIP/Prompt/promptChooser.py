import torch
from torch import nn
from Prompt.CoOp import PromptMaker
import CLIP.tokenizer as _tok_mod
from utils import encode_text_with_prompt_ensemble_equall

if hasattr(_tok_mod, 'tokenize'):
    tokenize = _tok_mod.tokenize
else:
    _st = _tok_mod.SimpleTokenizer()

    def tokenize(texts, context_length=77):
        if isinstance(texts, str):
            texts = [texts]
        sot = _st.encoder["<|startoftext|>"]
        eot = _st.encoder["<|endoftext|>"]
        all_tokens = [[sot] + _st.encode(t) + [eot] for t in texts]
        res = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        for i, tokens in enumerate(all_tokens):
            res[i, :min(len(tokens), context_length)] = torch.tensor(tokens[:context_length])
        return res


REAL_NAME = {
    'all': 'medical image',
    'Brain': 'Brain',
    'Liver': 'Liver',
    'Retina_RESC': 'retinal OCT',
    'Chest': 'Chest X-ray film',
    'Retina_OCT2017': 'retinal OCT',
    'Histopathology': 'histopathological image',
    'TB_Etapa1_Det': 'chest X-ray radiograph',
    'TB_Etapa2_NonTB': 'chest X-ray radiograph',
}

CUSTOM_CLINICAL_PROMPTS = {
    'TB_Etapa1_Det': {
        'normal': ['chest X-ray radiograph without pulmonary tuberculosis'],
        'abnormal': ['chest X-ray radiograph with pulmonary tuberculosis'],
    },
    'TB_Etapa2_NonTB': {
        'normal': ['normal healthy chest X-ray radiograph'],
        'abnormal': ['chest X-ray radiograph with non-tuberculosis lung disease'],
    },
}


class DummyOptimizer:
    def step(self):
        pass

    def zero_grad(self):
        pass


def _encode_prompt_list(clip_model, prompts, device):
    tokens = tokenize(prompts).to(device)
    emb = clip_model.encode_text(tokens)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    mean_emb = emb.mean(dim=0)
    mean_emb = mean_emb / mean_emb.norm()
    return mean_emb


class PromptChooser(nn.Module):
    def __init__(self, clip_model, args, device):
        super(PromptChooser, self).__init__()
        self.text_mood = args.text_mood
        self.lr = args.learning_rate

        if args.obj in CUSTOM_CLINICAL_PROMPTS:
            prompted_state_normal = CUSTOM_CLINICAL_PROMPTS[args.obj]['normal']
            prompted_state_abnormal = CUSTOM_CLINICAL_PROMPTS[args.obj]['abnormal']
        else:
            prompt_abnormal = [
                'damaged {}', 'broken {}', '{} with flaw', '{} with defect',
                '{} with damage', ' disease {}', 'abnormal {}'
            ]
            prompt_normal = [
                '{}', 'flawless {}', 'perfect {}', 'unblemished {}',
                '{} without flaw', '{} without defect', '{} without damage'
            ]
            prompted_state_normal = [state.format(REAL_NAME[args.obj]) for state in prompt_normal]
            prompted_state_abnormal = [state.format(REAL_NAME[args.obj]) for state in prompt_abnormal]

        if self.text_mood == 'fix':
            print('fix text (clinical prompts)')
            with torch.cuda.amp.autocast(), torch.no_grad():
                if args.obj in CUSTOM_CLINICAL_PROMPTS:
                    emb_n = _encode_prompt_list(clip_model, prompted_state_normal, device)
                    emb_ab = _encode_prompt_list(clip_model, prompted_state_abnormal, device)
                    self.text_features_fix = torch.stack([emb_n, emb_ab], dim=1)
                else:
                    self.text_features_fix = encode_text_with_prompt_ensemble_equall(
                        clip_model, REAL_NAME[args.obj], device
                    )
                self.text_optimizer = DummyOptimizer()
        else:
            self.prompt_maker_abnormal = PromptMaker(
                prompts={'abnormal': prompted_state_abnormal},
                clip_model=clip_model,
                n_ctx=8,
                CSC=True,
                class_token_position=["end", "front", "middle"]
            ).to(device)
            self.prompt_maker_abnormal.train()

            if self.text_mood == 'learnable_all':
                print('learnable all (clinical prompts)')
                self.prompt_maker_normal = PromptMaker(
                    prompts={'normal': prompted_state_normal},
                    clip_model=clip_model,
                    n_ctx=8,
                    CSC=True,
                    class_token_position=["end", "front", "middle"]
                ).to(device)
                self.prompt_maker_normal.train()

                self.text_optimizer = torch.optim.Adam(
                    [
                        {'params': self.prompt_maker_normal.prompt_learner.parameters(), 'lr': self.lr},
                        {'params': self.prompt_maker_abnormal.prompt_learner.parameters(), 'lr': self.lr}
                    ],
                    betas=(0.5, 0.999)
                )
            else:
                print('learnable abnormal (clinical prompts)')
                with torch.cuda.amp.autocast(), torch.no_grad():
                    if args.obj in CUSTOM_CLINICAL_PROMPTS:
                        emb_n = _encode_prompt_list(clip_model, prompted_state_normal, device)
                        self.text_features_normal = emb_n.unsqueeze(1)
                    else:
                        self.text_features_normal = encode_text_with_prompt_ensemble_equall(
                            clip_model, REAL_NAME[args.obj], device
                        )[:, 0].unsqueeze(1)
                self.text_optimizer = torch.optim.Adam(
                    [{'params': self.prompt_maker_abnormal.prompt_learner.parameters(), 'lr': self.lr}],
                    betas=(0.5, 0.999)
                )

    def forward(self):
        if self.text_mood == 'fix':
            return self.text_features_fix
        else:
            text_features_abnormal = self.prompt_maker_abnormal()
            if self.text_mood == 'learnable_all':
                text_features_normal = self.prompt_maker_normal()
                return torch.cat([text_features_normal, text_features_abnormal], dim=1)
            else:
                return torch.cat([self.text_features_normal, text_features_abnormal], dim=1)

    def save_prompt(self, save_dict):
        if self.text_mood == 'fix':
            save_dict['text_features_fix'] = self.text_features_fix
        elif self.text_mood == 'learnable_all':
            save_dict['prompt_maker_normal'] = self.prompt_maker_normal.state_dict()
            save_dict['prompt_maker_abnormal'] = self.prompt_maker_abnormal.state_dict()
        else:
            save_dict['prompt_maker_abnormal'] = self.prompt_maker_abnormal.state_dict()
        return save_dict