"""Demonstração ao vivo: o modelo final classifica imagens novas (enunciado 7.3).

    python -m src.prever foto.jpg
    python -m src.prever pasta_de_fotos/ --top 3
    python -m src.prever foto.jpg --figura demo.png         # foto + barras, para o slide
    python -m src.prever foto.jpg --run exp3_folhanet_s42   # outro modelo

Modelo padrão: a execução com maior F1 macro de validação (mesma regra do A5).
Pré-processamento: o MESMO da validação (Resize + normalização ImageNet), sem aumento.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from . import config as C
from .dados import criar_transformacoes, eh_sadia, lista_classes, nome_curto
from .modelos import criar_modelo

CONFIANCA_BAIXA = 0.50


def escolher_modelo_final():
    """run_id com maior F1 macro de validação entre as execuções com pesos salvos."""
    candidatos = []
    for arq in C.DIR_TREINOS.glob("*/resumo.json"):
        r = json.loads(arq.read_text(encoding="utf-8"))
        if (C.DIR_CHECKPOINTS / r["run_id"] / "melhor.pt").exists():
            candidatos.append(r)
    if not candidatos:
        raise SystemExit(f"Nenhuma execução com pesos em {C.DIR_CHECKPOINTS}. "
                         f"Treine (src/experimentos/todos.py) ou baixe os checkpoints (ver README).")
    return max(candidatos, key=lambda r: r["melhor_f1_val"])


def carregar(run_id=None, dispositivo="cpu"):
    if run_id:
        resumo = json.loads((C.DIR_TREINOS / run_id / "resumo.json").read_text(encoding="utf-8"))
    else:
        resumo = escolher_modelo_final()
    modelo = criar_modelo(resumo["rede"], variante=resumo.get("variante"))
    estado = torch.load(C.DIR_CHECKPOINTS / resumo["run_id"] / "melhor.pt", map_location=dispositivo)
    modelo.load_state_dict(estado)
    return modelo.eval().to(dispositivo), resumo


@torch.inference_mode()
def prever(modelo, imagem, tam, dispositivo):
    """Probabilidades softmax p(c|x) das 38 classes para uma imagem PIL."""
    _, tf_aval = criar_transformacoes(tam)
    x = tf_aval(imagem.convert("RGB")).unsqueeze(0).to(dispositivo)
    return torch.softmax(modelo(x).float(), dim=1)[0].cpu()


def listar_imagens(caminhos):
    for c in map(Path, caminhos):
        if c.is_dir():
            yield from sorted(p for p in c.iterdir() if p.suffix.lower() in C.EXTENSOES)
        else:
            yield c


def figura(imagem, probs, classes, top, titulo, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, idx = probs.topk(top)
    rotulos = [nome_curto(classes[i]) for i in idx]
    cores = ["#2ca02c" if eh_sadia(classes[i]) else "#d62728" for i in idx]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    ax[0].imshow(imagem)
    ax[0].axis("off")
    ax[1].barh(rotulos[::-1], p.numpy()[::-1], color=cores[::-1])
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("probabilidade (softmax)")
    for i, v in enumerate(p.numpy()[::-1]):
        ax[1].text(min(v + 0.01, 0.85), i, f"{v:.1%}", va="center")
    ax[1].set_title("verde = sadia · vermelho = doença")
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imagens", nargs="+", help="arquivos de imagem ou pastas")
    ap.add_argument("--run", help="run_id do modelo (padrão: o de maior F1 de validação)")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--figura", help="salva foto + barras (com várias imagens, vira prefixo)")
    args = ap.parse_args()

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = lista_classes()
    modelo, resumo = carregar(args.run, dispositivo)
    tam = C.RESOLUCAO[resumo["rede"]]
    print(f"Modelo: {resumo['run_id']} ({C.NOMES_EXIBICAO[resumo['rede']]}, "
          f"F1 macro de validação = {resumo['melhor_f1_val']:.4f}), entrada {tam}×{tam}, {dispositivo}")

    imagens = list(listar_imagens(args.imagens))
    for n, caminho in enumerate(imagens):
        imagem = Image.open(caminho).convert("RGB")
        probs = prever(modelo, imagem, tam, dispositivo)
        p, idx = probs.topk(args.top)
        melhor = classes[idx[0]]
        print(f"\n{caminho.name}: {nome_curto(melhor, 60)} "
              f"({'SADIA' if eh_sadia(melhor) else 'DOENÇA'}), {p[0]:.1%}")
        for pi, i in zip(p, idx):
            print(f"   {pi:>6.1%}  {'█' * round(float(pi) * 30):<30}  {nome_curto(classes[i], 60)}")
        if p[0] < CONFIANCA_BAIXA:
            print("   ⚠ confiança baixa: a foto pode estar fora das condições da base "
                  "(fundo uniforme, folha destacada) ou ser de uma cultura que a base não tem.")
        if args.figura:
            destino = (Path(args.figura) if len(imagens) == 1 else
                       Path(args.figura).with_name(f"{Path(args.figura).stem}_{n}{Path(args.figura).suffix or '.png'}"))
            figura(imagem, probs, classes, args.top,
                   f"{caminho.name}: {nome_curto(melhor, 60)} ({p[0]:.1%})", destino)
            print(f"   figura: {destino}")


if __name__ == "__main__":
    main()
