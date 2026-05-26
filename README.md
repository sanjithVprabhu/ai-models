# AIMODELS — Every major AI architecture from scratch

PyTorch (and NumPy where it teaches more) implementations of essentially every
important AI/ML model family, organized by lineage. Each file is self-contained:
imports → model → tiny synthetic demo → `if __name__ == "__main__": main()`.

```
pip install -r requirements.txt
python 00_foundations/02_mlp_from_scratch_numpy.py
python 05_transformers_core/03_gpt.py
python 06_modern_llms/05_mamba.py
```

## Index

### 00 — Foundations
- [01 Perceptron](00_foundations/01_perceptron.py)
- [02 MLP from scratch (NumPy, manual backprop)](00_foundations/02_mlp_from_scratch_numpy.py)
- [03 MLP (PyTorch)](00_foundations/03_mlp_pytorch.py)
- [04 Autoencoder](00_foundations/04_autoencoder.py)
- [05 Denoising Autoencoder](00_foundations/05_denoising_autoencoder.py)
- [06 Variational Autoencoder](00_foundations/06_vae.py)
- [07 Restricted Boltzmann Machine](00_foundations/07_rbm.py)
- [08 Deep Belief Network](00_foundations/08_dbn.py)

### 01 — Convolutional
- [01 LeNet-5](01_convolutional/01_lenet.py)
- [02 AlexNet](01_convolutional/02_alexnet.py)
- [03 VGG-16](01_convolutional/03_vgg.py)
- [04 Inception / GoogLeNet](01_convolutional/04_inception.py)
- [05 ResNet](01_convolutional/05_resnet.py)
- [06 DenseNet](01_convolutional/06_densenet.py)
- [07 MobileNet](01_convolutional/07_mobilenet.py)
- [08 EfficientNet](01_convolutional/08_efficientnet.py)
- [09 U-Net](01_convolutional/09_unet.py)

### 02 — Recurrent
- [01 Vanilla RNN](02_recurrent/01_rnn.py)
- [02 LSTM (cell from scratch)](02_recurrent/02_lstm.py)
- [03 GRU (cell from scratch)](02_recurrent/03_gru.py)
- [04 Bidirectional RNN](02_recurrent/04_bidirectional.py)
- [05 Seq2Seq](02_recurrent/05_seq2seq.py)
- [06 Seq2Seq + Bahdanau attention](02_recurrent/06_seq2seq_attention.py)

### 03 — Embeddings
- [01 Word2Vec Skip-gram](03_embeddings/01_word2vec_skipgram.py)
- [02 Word2Vec CBOW](03_embeddings/02_word2vec_cbow.py)
- [03 GloVe](03_embeddings/03_glove.py)
- [04 FastText](03_embeddings/04_fasttext.py)

### 04 — Generative
- [01 GAN](04_generative/01_gan.py)
- [02 DCGAN](04_generative/02_dcgan.py)
- [03 Conditional GAN](04_generative/03_cgan.py)
- [04 WGAN-GP](04_generative/04_wgan_gp.py)
- [05 CycleGAN](04_generative/05_cyclegan.py)
- [06 StyleGAN](04_generative/06_stylegan.py)
- [07 Pix2Pix](04_generative/07_pix2pix.py)
- [08 RealNVP](04_generative/08_realnvp.py)
- [09 DDPM](04_generative/09_ddpm.py)
- [10 Score-based SDE](04_generative/10_score_sde.py)

### 05 — Transformers (core lineage)
- [01 Original Transformer (Vaswani 2017)](05_transformers_core/01_attention_is_all_you_need.py)
- [02 BERT](05_transformers_core/02_bert.py)
- [03 GPT-1](05_transformers_core/03_gpt.py)
- [04 GPT-2/3 + training loop](05_transformers_core/04_gpt2_train_loop.py)
- [05 T5](05_transformers_core/05_t5.py)
- [06 BART](05_transformers_core/06_bart.py)
- [07 RoBERTa](05_transformers_core/07_roberta.py)
- [08 ALBERT](05_transformers_core/08_albert.py)
- [09 XLNet](05_transformers_core/09_xlnet.py)
- [10 ELECTRA](05_transformers_core/10_electra.py)
- [11 DistilBERT](05_transformers_core/11_distilbert.py)
- [12 DeBERTa](05_transformers_core/12_deberta.py)
- [13 Reformer (LSH attention)](05_transformers_core/13_reformer_lsh.py)
- [14 Longformer](05_transformers_core/14_longformer.py)
- [15 BigBird](05_transformers_core/15_bigbird.py)
- [16 Performer (FAVOR+)](05_transformers_core/16_performer.py)
- [17 Linformer](05_transformers_core/17_linformer.py)
- [18 ViT](05_transformers_core/18_vit.py)
- [19 Swin Transformer](05_transformers_core/19_swin.py)
- [20 DETR](05_transformers_core/20_detr.py)
- [21 CLIP](05_transformers_core/21_clip.py)
- [22 DALL·E-style (dVAE + AR prior)](05_transformers_core/22_dalle.py)
- [23 Whisper-style audio transformer](05_transformers_core/23_whisper.py)

### 06 — Modern LLMs & post-transformer
- [01 LLaMA (RMSNorm + SwiGLU + RoPE + GQA)](06_modern_llms/01_llama.py)
- [02 Mixtral-style MoE](06_modern_llms/02_mixtral_moe.py)
- [03 RWKV](06_modern_llms/03_rwkv.py)
- [04 RetNet](06_modern_llms/04_retnet.py)
- [05 Mamba (S6 selective SSM)](06_modern_llms/05_mamba.py)
- [06 Mamba-2](06_modern_llms/06_mamba2.py)
- [07 Hyena](06_modern_llms/07_hyena.py)
- [08 xLSTM](06_modern_llms/08_xlstm.py)
- [09 Griffin / Hawk](06_modern_llms/09_griffin.py)
- [10 Jamba (Mamba+Attn+MoE)](06_modern_llms/10_jamba.py)

### 07 — Reinforcement Learning & RLHF
- [01 Tabular Q-Learning](07_rl/01_q_learning.py)
- [02 DQN](07_rl/02_dqn.py)
- [03 REINFORCE](07_rl/03_reinforce.py)
- [04 A2C](07_rl/04_a2c.py)
- [05 PPO](07_rl/05_ppo.py)
- [06 DDPG](07_rl/06_ddpg.py)
- [07 SAC](07_rl/07_sac.py)
- [08 AlphaZero-style MCTS](07_rl/08_alphazero_mcts.py)
- [09 Full RLHF pipeline (SFT → RM → PPO)](07_rl/09_rlhf_pipeline.py)
- [10 DPO](07_rl/10_dpo.py)
- [11 GRPO](07_rl/11_grpo.py)
- [12 Decision Transformer](07_rl/12_decision_transformer.py)

### 08 — Graph Neural Networks
- [01 GCN](08_graph/01_gcn.py)
- [02 GAT](08_graph/02_gat.py)
- [03 GraphSAGE](08_graph/03_graphsage.py)
- [04 MPNN](08_graph/04_mpnn.py)

### 09 — Other notable
- [01 Neural ODE](09_other/01_neural_ode.py)
- [02 Capsule Network](09_other/02_capsule_net.py)
- [03 Memory Network](09_other/03_memory_network.py)
- [04 Pointer Network](09_other/04_pointer_network.py)
- [05 Mixture Density Network](09_other/05_mdn.py)
- [06 Siamese](09_other/06_siamese.py)
- [07 Triplet](09_other/07_triplet.py)
