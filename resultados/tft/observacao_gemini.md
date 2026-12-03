Para o seu cenário — séries curtas ($24$ meses por trecho), centenas de trechos em painel e **quedas ou saltos abruptos** (*changepoints* causados por obras de manutenção/restauração que zeram ou recuperam o ICM de um mês para o outro) — existem três famílias de arquiteturas da literatura moderna de séries temporais que lidam excepcionalmente bem com isso:

---

### 1. Transformers de Séries Temporais com Atenção Dispersa / *Patching* (`PatchTST` e `Temporal Fusion Transformer — TFT`)

* **Temporal Fusion Transformer (TFT):** É o modelo mais alinhado com engenharia de infraestrutura. Ele combina camadas recorrentes locais com **atenção multi-cabeça** e **redes de seleção de variáveis (*Variable Selection Networks*)**, além de permitir **previsão quantílica** (estimando não apenas a média esperada, mas intervalos de confiança superior e inferior). Quando ocorre uma manutenção atípica, o TFT identifica quais covariáveis (como variação abrupta recente) pesam mais e ajusta a incerteza.
* **PatchTST:** Em vez de olhar passo a passo, divide a janela em pequenos blocos (*patches*) e aplica *Self-Attention*. Como você tem centenas de trechos independentes (*channel-independence*), ele aprende padrões compartilhados entre todos os segmentos da rodovia sem sofrer com o fato de cada série individual ter apenas 24 meses.

---

### 2. Modelos Lineares Especializados em Decomposição (`N-HiTS` e `DLinear`)

* **N-HiTS (*Neural Hierarchical Interpolation for Time Series*):** Projetado especificamente para previsão multi-horizonte ($H=3$). Ele decompõe o sinal residual hierarquicamente em diferentes frequências: um bloco captura a tendência lenta de degradação do pavimento, enquanto blocos de alta frequência capturam choques bruscos (como chuvas intensas ou intervenções pontuais) e interpolam cada horizonte separadamente.
* **DLinear:** Separa a série em **tendência** (via média móvel) e **resíduo**, aplicando camadas lineares diretas sobre cada componente. Por ter pouquíssimos parâmetros, evita o *overfitting* comum em séries curtas de 24 meses e reage imediatamente a degraus de nível (como uma obra de restauração) sem a "inércia" de uma LSTM.

---

### 3. Modelos de Espaço de Estados Seletivos (`Mamba` / `S4`)

* **Mamba (Selective State Space Models):** Diferente das RNNs tradicionais que comprimem o histórico com pesos fixos, o Mamba possui parâmetros dependentes da entrada (*selection mechanism*). Na prática, se o ICM sofre uma mudança brusca por manutenção, o modelo consegue "esquecer" seletivamente o estado degradado anterior e reiniciar a trajetória a partir do novo patamar, mantendo complexidade linear.

---

### Uma Observação Metodológica Importante sobre o "Efeito Manutenção"

No seu estudo atual, mesmo a melhor arquitetura neural esbarra em um limite físico fundamental: **nenhum modelo puramente histórico consegue adivinhar *quando* uma equipe de manutenção vai entrar na rodovia no futuro ($t+1, t+2, t+3$)** se não houver uma variável exógena indicando obras planejadas ou histórico de intervenções.

* **O que os modelos aprendem hoje:** Quando o reparo já ocorreu dentro da janela de entrada ($t-5 \dots t$), arquiteturas com **atenção** (`CNN–BiLSTM–Attention`), **conexões diretas** (`LSTM–FCNN`) ou **árvores** (`XGBoost`) conseguem detectar o degrau e estabilizar os próximos meses.
* **Como justificar isso na discussão do seu artigo:** Você pode apontar exatamente essa limitação como **trabalhos futuros** — sugerindo a incorporação de covariáveis de intervenção/manutenção (ou covariáveis futuras conhecidas) aliadas a arquiteturas como **TFT** ou **N-HiTS** para modelar explicitamente regimes de degradação vs. restauração.