# ==============================================================================
# BENCHMARK, COMPARATIVO E TESTES ESTATÍSTICOS (TP2 CRIPTOGRAFIA APLICADA)
# PYTHON PURO (ZERO LIBS EXTERNAS - APENAS STDLIB: math, time, random, json, pathlib)
# ==============================================================================
import json
import math
import random
import time
from pathlib import Path

from app import (
    VOCABULARIO,
    VOCABULARIO_COBERTURA_256,
    N,
    PALAVRA_PARA_ID,
    ID_PARA_PALAVRA,
    MOTOR_OPTIMO_256,
    MOTOR_TATICO_20,
    chacha20_block,
    normalizar_chave_256bits,
    validar_vetor_rfc8439,
    validar_vetor_aead_rfc8439_secao282,
    derivar_deslocamentos_chacha20,
    cifrar_com_chacha20,
    cifrar_aead_lexical,
    decifrar_aead_lexical,
    cifrar_rfc8439_base256,
    decifrar_rfc8439_base256,
    cifrar_rfc8439_indexed_base256,
    decifrar_rfc8439_indexed_base256,
    cifrar_rfc8439_packed_base256,
    decifrar_rfc8439_packed_base256,
    cifrar_rfc8439_ascii,
    decifrar_rfc8439_ascii,
)
from poly1305 import validar_vetor_poly1305_rfc8439


# ------------------------------------------------------------------------------
# FUNÇÕES ESTATÍSTICAS EXATAS EM PYTHON PURO (ZERO SCIPY)
# ------------------------------------------------------------------------------

def _gamma_p_series(a: float, x: float) -> float:
    """Série de potência para função gama incompleta regularizada inferior P(a, x)."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    summ = 1.0 / a
    delta = summ
    for _ in range(1, 500):
        ap += 1.0
        delta *= x / ap
        summ += delta
        if abs(delta) < abs(summ) * 1e-14:
            break
    return summ * math.exp(-x + a * math.log(x) - gln)


def _gamma_q_cf(a: float, x: float) -> float:
    """Fração contínua de Lentz para função gama incompleta regularizada superior Q(a, x)."""
    gln = math.lgamma(a)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_p_value(chi_sq: float, df: int) -> float:
    """Calcula p-value exato P(X >= chi_sq) para distribuição Chi-Quadrado com df graus de liberdade."""
    if chi_sq <= 0.0:
        return 1.0
    a = df / 2.0
    x = chi_sq / 2.0
    if x < a + 1.0:
        return max(0.0, 1.0 - _gamma_p_series(a, x))
    return max(0.0, _gamma_q_cf(a, x))


def chi2_two_tailed_p(p_upper: float) -> float:
    """p-value bilateral exato para teste de adequação Qui-Quadrado (deteta sub e sobre-dispersão)."""
    return min(1.0, 2.0 * min(p_upper, 1.0 - p_upper))


def ks_uniform_test(p_values: list[float]) -> tuple[float, float]:
    """Teste Kolmogorov-Smirnov de 1 amostra contra U(0, 1) (fórmula assintótica de Stephens/Kolmogorov)."""
    n = len(p_values)
    if n == 0:
        return 0.0, 1.0
    xs = sorted(p_values)
    d_plus = max((i + 1) / n - x for i, x in enumerate(xs))
    d_minus = max(x - i / n for i, x in enumerate(xs))
    d = max(d_plus, d_minus)
    en = math.sqrt(n)
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-6:
        return d, 1.0
    s = 0.0
    for k in range(1, 100):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        s += term
        if abs(term) < 1e-12:
            break
    return d, max(0.0, min(1.0, s))


def teste_bigramas_independencia(tokens: list[str], tamanho_vocab: int, mapa_id: dict[str, int] | None = None) -> dict[str, float | int]:
    """Teste qui-quadrado de independência de transições de 1.ª ordem (invariante à permutação do léxico)."""
    mapa = PALAVRA_PARA_ID if mapa_id is None else mapa_id
    idxs = [mapa[t] for t in tokens]
    n_pairs = len(idxs) - 1
    counts = [[0] * tamanho_vocab for _ in range(tamanho_vocab)]
    row_sum = [0] * tamanho_vocab
    col_sum = [0] * tamanho_vocab
    for i in range(n_pairs):
        a, b = idxs[i], idxs[i + 1]
        counts[a][b] += 1
        row_sum[a] += 1
        col_sum[b] += 1
    chi2 = 0.0
    for a in range(tamanho_vocab):
        if row_sum[a] == 0:
            continue
        for b in range(tamanho_vocab):
            if col_sum[b] == 0:
                continue
            exp = (row_sum[a] * col_sum[b]) / n_pairs
            diff = counts[a][b] - exp
            chi2 += (diff * diff) / exp
    df = (tamanho_vocab - 1) ** 2
    p_up = chi2_p_value(chi2, df)
    return {"chi2": chi2, "df": df, "p_value": p_up, "p_two_tailed": chi2_two_tailed_p(p_up)}


def teste_ljung_box(r_lags: list[float], m: int) -> dict[str, float | int]:
    """Estatística conjunta de Ljung-Box Q(K) sobre autocorrelações r_1..r_K."""
    k_max = len(r_lags)
    q = m * (m + 2) * sum((r_lags[k - 1] ** 2) / (m - k) for k in range(1, k_max + 1))
    p_up = chi2_p_value(q, k_max)
    return {"Q": q, "df": k_max, "p_value": p_up}


def caracterizar_lexico_cobertura(vocab: list[str]) -> dict[str, float | int | bool]:
    """Caracterização quantitativa do léxico de cobertura benigno V_cover."""
    lens = [len(w) for w in vocab]
    mean_l = sum(lens) / len(lens)
    std_l = math.sqrt(sum((x - mean_l) ** 2 for x in lens) / (len(lens) - 1))
    chars = sorted(set("".join(vocab)))
    return {
        "size": len(vocab),
        "unique": len(set(vocab)),
        "min_len": min(lens),
        "max_len": max(lens),
        "mean_len": mean_l,
        "std_len": std_l,
        "alphabet_size": len(chars),
        "all_lowercase_ascii_alpha": all(w.isascii() and w.isalpha() and w.islower() for w in vocab),
        "zero_whitespace": all(not any(c.isspace() for c in w) for w in vocab),
    }


def student_t_two_tailed_p(t_stat: float, df: int) -> float:
    """
    Calcula p-value bilateral exato para teste t de Student via quadratura de Simpson
    sobre a densidade de Student-t (para df=299, precisão > 10^-12).
    """
    t_abs = abs(t_stat)
    if t_abs == 0.0:
        return 1.0
    # PDF de Student-t: c * (1 + u^2 / df)^(-(df+1)/2)
    log_c = math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)
    c = math.exp(log_c)

    def pdf(u: float) -> float:
        return c * ((1.0 + (u * u) / df) ** (-0.5 * (df + 1)))

    # Integra de 0 até t_abs via Simpson composto (1000 subintervalos)
    steps = 1000
    h = t_abs / steps
    s = pdf(0.0) + pdf(t_abs)
    for k in range(1, steps):
        s += (4.0 if k % 2 == 1 else 2.0) * pdf(k * h)
    cdf_half = (h / 3.0) * s
    return max(0.0, 1.0 - 2.0 * cdf_half)


# ------------------------------------------------------------------------------
# CIFRAS COMPARATIVAS IMPLEMENTADAS EM PYTHON PURO
# ------------------------------------------------------------------------------

def cifra_substituicao_estatica(tokens: list[str], mapa_permutacao: dict[str, str]) -> list[str]:
    """Cifra de substituição monoalfabética / codebook estático clássico."""
    return [mapa_permutacao[t] for t in tokens]


def cifra_vigenere_codebook(tokens: list[str], chave_ids: list[int]) -> list[str]:
    """Cifra polialfabética estilo Vigenère aplicada ao vocabulário modular N."""
    k_len = len(chave_ids)
    return [
        ID_PARA_PALAVRA[(PALAVRA_PARA_ID[token] + chave_ids[i % k_len]) % N]
        for i, token in enumerate(tokens)
    ]


class RC4Stream:
    """Implementação pura do stream cipher RC4 (KSA + PRGA) para comparação."""
    def __init__(self, key: list[int]):
        self.S = list(range(256))
        j = 0
        for i in range(256):
            j = (j + self.S[i] + key[i % len(key)]) & 0xFF
            self.S[i], self.S[j] = self.S[j], self.S[i]
        self.i = 0
        self.j = 0

    def next_byte(self) -> int:
        self.i = (self.i + 1) & 0xFF
        self.j = (self.j + self.S[self.i]) & 0xFF
        self.S[self.i], self.S[self.j] = self.S[self.j], self.S[self.i]
        return self.S[(self.S[self.i] + self.S[self.j]) & 0xFF]


def cifra_rc4_codebook(tokens: list[str], key_bytes: list[int]) -> list[str]:
    """Cifra de fluxo RC4 aplicada sobre o vocabulário N."""
    rc4 = RC4Stream(key_bytes)
    cifrado = []
    for token in tokens:
        b1 = rc4.next_byte()
        b2 = rc4.next_byte()
        shift = ((b1 << 8) | b2) % N
        c_id = (PALAVRA_PARA_ID[token] + shift) % N
        cifrado.append(ID_PARA_PALAVRA[c_id])
    return cifrado


def cifra_chacha20_stream_tokens(tokens: list[str], key_bytes: list[int], nonce_bytes: list[int], modulo: int = 256) -> list[str]:
    """Cifra modular direta sobre tokens pré-tokenizados (comparação justa sem parsing repetido)."""
    deslocamentos = derivar_deslocamentos_chacha20(key_bytes, nonce_bytes, len(tokens), modulo, rejection_sampling=True)
    if modulo == 256:
        op_map = MOTOR_OPTIMO_256.op_para_id
        cob_map = MOTOR_OPTIMO_256.id_para_cob
        return [cob_map[(op_map[t] + deslocamentos[i]) % 256] for i, t in enumerate(tokens)]
    return [ID_PARA_PALAVRA[(PALAVRA_PARA_ID[t] + deslocamentos[i]) % N] for i, t in enumerate(tokens)]


# ------------------------------------------------------------------------------
# MÉTRICAS ESTATÍSTICAS
# ------------------------------------------------------------------------------

def calcular_entropia_shannon(tokens: list[str]) -> float:
    """Calcula entropia empírica de Shannon em bits por símbolo."""
    if not tokens:
        return 0.0
    contagens: dict[str, int] = {}
    for t in tokens:
        contagens[t] = contagens.get(t, 0) + 1
    total = len(tokens)
    return -sum((c / total) * math.log2(c / total) for c in contagens.values())


def teste_qui_quadrado(tokens: list[str], tamanho_vocab: int, mapa_id: dict[str, int] | None = None) -> tuple[float, float, float]:
    """Retorna (chi_sq, esperado, p_value) sob hipótese nula de uniformidade em Z_N."""
    total = len(tokens)
    if total == 0:
        return 0.0, 0.0, 1.0
    mapa = PALAVRA_PARA_ID if mapa_id is None else mapa_id
    esperado = total / tamanho_vocab
    contagens = [0] * tamanho_vocab
    for t in tokens:
        contagens[mapa[t]] += 1
    chi_sq = sum(((obs - esperado) ** 2) / esperado for obs in contagens)
    p_val = chi2_p_value(chi_sq, tamanho_vocab - 1)
    return chi_sq, esperado, p_val


def teste_autocorrelacao_serial(tokens: list[str], lag: int = 1, mapa_id: dict[str, int] | None = None) -> float:
    """Calcula coeficiente de autocorrelação serial r_k (lag k) sobre índices modulares."""
    m = len(tokens)
    if m <= lag:
        return 0.0
    mapa = PALAVRA_PARA_ID if mapa_id is None else mapa_id
    indices = [mapa[t] for t in tokens]
    media = sum(indices) / m
    numerador = sum((indices[i] - media) * (indices[i + lag] - media) for i in range(m - lag))
    denominador = sum((x - media) ** 2 for x in indices)
    return 0.0 if denominador == 0 else numerador / denominador


# ------------------------------------------------------------------------------
# 1. STRICT AVALANCHE CRITERION (SAC)
# ------------------------------------------------------------------------------

def teste_avalanche_chacha20(iteracoes: int = 300) -> dict[str, float]:
    amostras_bits = []
    total_bits_bloco = 512
    nonce = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    random.seed(42)
    for _ in range(iteracoes):
        chave_base = [random.randint(0, 255) for _ in range(32)]
        bloco_base = chacha20_block(chave_base, 1, nonce)
        byte_flip = random.randint(0, 31)
        bit_flip = random.randint(0, 7)
        chave_mod = list(chave_base)
        chave_mod[byte_flip] ^= (1 << bit_flip)
        bloco_mod = chacha20_block(chave_mod, 1, nonce)
        diff_bits = sum((b1 ^ b2).bit_count() for b1, b2 in zip(bloco_base, bloco_mod))
        amostras_bits.append(diff_bits)

    media_bits = sum(amostras_bits) / iteracoes
    desvio_padrao = math.sqrt(sum((x - media_bits) ** 2 for x in amostras_bits) / (iteracoes - 1))
    t_stat = (media_bits - 256.0) / (desvio_padrao / math.sqrt(iteracoes))
    p_val = student_t_two_tailed_p(t_stat, iteracoes - 1)
    return {
        "media_bits": media_bits,
        "desvio_padrao": desvio_padrao,
        "percentual": (media_bits / total_bits_bloco) * 100.0,
        "t_stat": t_stat,
        "p_value": p_val,
    }


def teste_avalanche_nonce_chacha20(iteracoes: int = 300) -> dict[str, float]:
    amostras_bits = []
    total_bits_bloco = 512
    random.seed(84)
    chave = [random.randint(0, 255) for _ in range(32)]
    for _ in range(iteracoes):
        nonce_base = [random.randint(0, 255) for _ in range(12)]
        bloco_base = chacha20_block(chave, 1, nonce_base)
        byte_flip = random.randint(0, 11)
        bit_flip = random.randint(0, 7)
        nonce_mod = list(nonce_base)
        nonce_mod[byte_flip] ^= (1 << bit_flip)
        bloco_mod = chacha20_block(chave, 1, nonce_mod)
        diff_bits = sum((b1 ^ b2).bit_count() for b1, b2 in zip(bloco_base, bloco_mod))
        amostras_bits.append(diff_bits)

    media_bits = sum(amostras_bits) / iteracoes
    desvio_padrao = math.sqrt(sum((x - media_bits) ** 2 for x in amostras_bits) / (iteracoes - 1))
    t_stat = (media_bits - 256.0) / (desvio_padrao / math.sqrt(iteracoes))
    p_val = student_t_two_tailed_p(t_stat, iteracoes - 1)
    return {
        "media_bits": media_bits,
        "desvio_padrao": desvio_padrao,
        "percentual": (media_bits / total_bits_bloco) * 100.0,
        "t_stat": t_stat,
        "p_value": p_val,
    }


def teste_sac_matriz_nonce(rep_por_bit: int = 100) -> dict[str, float | int]:
    """
    Matriz completa do Strict Avalanche Criterion (96 bits de nonce x 512 bits de saída = 49.152 células),
    testando cada bit de entrada individualmente em rep_por_bit pares (chave, nonce) aleatórios.
    """
    rng = random.Random(101)
    # 96 linhas x 512 colunas
    lo_95 = 0.5 - 1.96 * math.sqrt(0.25 / rep_por_bit)
    hi_95 = 0.5 + 1.96 * math.sqrt(0.25 / rep_por_bit)
    in_95 = 0
    total_cells = 96 * 512
    sum_p = 0.0
    sum_p2 = 0.0
    min_p = 1.0
    max_p = 0.0

    for bit_idx in range(96):
        byte_pos = bit_idx >> 3
        mask = 1 << (bit_idx & 7)
        col_counts = [0] * 512
        for _ in range(rep_por_bit):
            key = [rng.randint(0, 255) for _ in range(32)]
            nonce = [rng.randint(0, 255) for _ in range(12)]
            b0 = chacha20_block(key, 1, nonce)
            nonce[byte_pos] ^= mask
            b1 = chacha20_block(key, 1, nonce)
            for j in range(64):
                x = b0[j] ^ b1[j]
                if x:
                    base = j << 3
                    for k in range(8):
                        if (x >> k) & 1:
                            col_counts[base + k] += 1
        for c in col_counts:
            p = c / rep_por_bit
            sum_p += p
            sum_p2 += p * p
            if p < min_p:
                min_p = p
            if p > max_p:
                max_p = p
            if lo_95 <= p <= hi_95:
                in_95 += 1

    mean_p = sum_p / total_cells
    std_p = math.sqrt((sum_p2 / total_cells) - mean_p * mean_p)
    return {
        "input_bits": 96,
        "output_bits": 512,
        "rep_per_bit": rep_por_bit,
        "total_cells": total_cells,
        "mean_p": mean_p,
        "std_p": std_p,
        "ideal_std_p": math.sqrt(0.25 / rep_por_bit),
        "min_p": min_p,
        "max_p": max_p,
        "frac_within_95_band_pct": (in_95 / total_cells) * 100.0,
    }


def teste_avalanche_aead_lexical(trials: int = 200, msg_len: int = 60) -> dict[str, float]:
    """Avalia difusão ao nível do pacote Lexical AEAD Z_256 (ciphertext e tag Poly1305)."""
    rng = random.Random(303)
    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    ct_diff_pt, tag_tok_pt, tag_bit_pt = [], [], []
    ct_diff_nn, tag_tok_nn, tag_bit_nn = [], [], []
    c2i = MOTOR_OPTIMO_256.cover_to_id

    for _ in range(trials):
        words = [VOCABULARIO[rng.randrange(N)] for _ in range(msg_len)]
        nonce = [rng.randint(0, 255) for _ in range(12)]
        pkt0 = cifrar_aead_lexical(" ".join(words), chave_64, nonce)
        ct0, tg0 = pkt0[12:-16], pkt0[-16:]

        # Mutação de 1 token de plaintext
        w_mod = list(words)
        pos = rng.randrange(msg_len)
        w_mod[pos] = VOCABULARIO[(PALAVRA_PARA_ID[w_mod[pos]] + 1) % N]
        pkt1 = cifrar_aead_lexical(" ".join(w_mod), chave_64, nonce)
        ct1, tg1 = pkt1[12:-16], pkt1[-16:]
        ct_diff_pt.append(sum(a != b for a, b in zip(ct0, ct1)) / msg_len * 100.0)
        tag_tok_pt.append(sum(a != b for a, b in zip(tg0, tg1)) / 16.0 * 100.0)
        tag_bit_pt.append(sum((c2i[a] ^ c2i[b]).bit_count() for a, b in zip(tg0, tg1)) / 128.0 * 100.0)

        # Mutação de 1 bit no nonce
        n_mod = list(nonce)
        n_mod[rng.randrange(12)] ^= (1 << rng.randrange(8))
        pkt2 = cifrar_aead_lexical(" ".join(words), chave_64, n_mod)
        ct2, tg2 = pkt2[12:-16], pkt2[-16:]
        ct_diff_nn.append(sum(a != b for a, b in zip(ct0, ct2)) / msg_len * 100.0)
        tag_tok_nn.append(sum(a != b for a, b in zip(tg0, tg2)) / 16.0 * 100.0)
        tag_bit_nn.append(sum((c2i[a] ^ c2i[b]).bit_count() for a, b in zip(tg0, tg2)) / 128.0 * 100.0)

    return {
        "trials": trials,
        "msg_len": msg_len,
        "pt_flip_ct_tok_pct": sum(ct_diff_pt) / trials,
        "pt_flip_tag_tok_pct": sum(tag_tok_pt) / trials,
        "pt_flip_tag_bit_pct": sum(tag_bit_pt) / trials,
        "nonce_flip_ct_tok_pct": sum(ct_diff_nn) / trials,
        "nonce_flip_tag_tok_pct": sum(tag_tok_nn) / trials,
        "nonce_flip_tag_bit_pct": sum(tag_bit_nn) / trials,
    }
# ------------------------------------------------------------------------------
# 2. ESCALABILIDADE DE VOCABULÁRIO (COM E SEM REJECTION SAMPLING)
# ------------------------------------------------------------------------------

def teste_escalabilidade_vocabulario(tamanho_amostra: int = 5000) -> list[dict[str, float | int | str | bool]]:
    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    chave_bytes = normalizar_chave_256bits(chave_64)
    nonce = [10, 25, 43, 77, 99, 12, 84, 53, 21, 65, 33, 90]

    random.seed(99)
    indices_claros = [0 if random.random() < 0.85 else 3 for _ in range(tamanho_amostra)]

    configs = [
        ("N=16", 16, True),
        ("N=20 (Naive mod)", 20, False),
        ("N=20 (Rej. Sampling)", 20, True),
        ("N=64", 64, True),
        ("N=128", 128, True),
        ("N=256 (Optimal)", 256, True),
    ]

    resultados = []
    for label, n_dim, rs in configs:
        deslocamentos = derivar_deslocamentos_chacha20(
            chave_bytes, nonce, tamanho_amostra, n_dim, rejection_sampling=rs
        )
        indices_cif = [(p + d) % n_dim for p, d in zip(indices_claros, deslocamentos)]
        contagens = [0] * n_dim
        for idx in indices_cif:
            contagens[idx] += 1

        entropia = -sum((c / tamanho_amostra) * math.log2(c / tamanho_amostra) for c in contagens if c > 0)
        esperado = tamanho_amostra / n_dim
        chi_sq = sum(((obs - esperado) ** 2) / esperado for obs in contagens)
        df = n_dim - 1
        p_val = chi2_p_value(chi_sq, df)

        resto = 65536 % n_dim
        delta_p = 0.0 if (resto == 0 or rs) else (1.0 / 65536.0)
        tvd = 0.0 if (resto == 0 or rs) else (resto * (n_dim - resto)) / (n_dim * 65536.0)

        resultados.append({
            "label": label,
            "n": n_dim,
            "rejection_sampling": rs,
            "entropia_empirica": entropia,
            "entropia_maxima": math.log2(n_dim),
            "chi_quadrado": chi_sq,
            "df": df,
            "p_value": p_val,
            "p_two_tailed": chi2_two_tailed_p(p_val),
            "delta_p": delta_p,
            "tvd": tvd,
        })
    return resultados


# ------------------------------------------------------------------------------
# 3. AUDITORIA DE VIÉS MSB EM PREÂMBULO E TAG (PROPOSIÇÃO DE DIVISIBILIDADE)
# ------------------------------------------------------------------------------

def teste_vies_msb_preambulo_tag(amostras: int = 2000) -> dict[str, dict[str, float | int]]:
    """
    Comprova empiricamente a Proposição de Divisibilidade Base-N:
    - N=20 (não potência de 2): dígito MSB do nonce só assume {0, 1} (2/20) e da tag {0..6} (7/20).
    - N=256 (2^8, 8 | gcd(96, 128)=32): 100% uniforme em todos os 256 termos (p > 0.05).
    """
    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    msg = "atacar base amanha esperar reforcos norte"
    random.seed(2026)

    msb_n20_nonce, msb_n20_tag = [], []
    msb_n256_nonce, msb_n256_tag = [], []

    for _ in range(amostras):
        nonce = [random.randint(0, 255) for _ in range(12)]
        p20 = MOTOR_TATICO_20.cifrar(msg, chave_64, nonce)
        p256 = MOTOR_OPTIMO_256.cifrar(msg, chave_64, nonce)
        msb_n20_nonce.append(p20[MOTOR_TATICO_20.len_nonce_tokens - 1])
        msb_n20_tag.append(p20[-1])
        msb_n256_nonce.append(p256[MOTOR_OPTIMO_256.len_nonce_tokens - 1])
        msb_n256_tag.append(p256[-1])

    chi2_20_n, _, p_20_n = teste_qui_quadrado(msb_n20_nonce, 20, PALAVRA_PARA_ID)
    chi2_20_t, _, p_20_t = teste_qui_quadrado(msb_n20_tag, 20, PALAVRA_PARA_ID)
    chi2_256_n, _, p_256_n = teste_qui_quadrado(msb_n256_nonce, 256, MOTOR_OPTIMO_256.cob_para_id)
    chi2_256_t, _, p_256_t = teste_qui_quadrado(msb_n256_tag, 256, MOTOR_OPTIMO_256.cob_para_id)

    hist_20_n = [0] * 20
    for w in msb_n20_nonce:
        hist_20_n[PALAVRA_PARA_ID[w]] += 1
    hist_20_t = [0] * 20
    for w in msb_n20_tag:
        hist_20_t[PALAVRA_PARA_ID[w]] += 1

    return {
        "N20_nonce_msb": {
            "unique_observed": len(set(msb_n20_nonce)),
            "vocab_size": 20,
            "chi_sq": chi2_20_n,
            "p_value": p_20_n,
            "hist_20": hist_20_n,
        },
        "N20_tag_msb": {
            "unique_observed": len(set(msb_n20_tag)),
            "vocab_size": 20,
            "chi_sq": chi2_20_t,
            "p_value": p_20_t,
            "hist_20": hist_20_t,
        },
        "N256_nonce_msb": {
            "unique_observed": len(set(msb_n256_nonce)),
            "vocab_size": 256,
            "chi_sq": chi2_256_n,
            "p_value": p_256_n,
            "p_two_tailed": chi2_two_tailed_p(p_256_n),
        },
        "N256_tag_msb": {
            "unique_observed": len(set(msb_n256_tag)),
            "vocab_size": 256,
            "chi_sq": chi2_256_t,
            "p_value": p_256_t,
            "p_two_tailed": chi2_two_tailed_p(p_256_t),
        },
    }


def teste_multiseed_uniformidade(
    num_runs_stream: int = 50,
    num_runs_msb: int = 30,
    amostras_stream: int = 5000,
    amostras_msb: int = 2000,
) -> dict[str, dict[str, float | int]]:
    """
    Valida uniformidade de segunda ordem (p-values ~ U(0,1)) em múltiplas sementes independentes
    usando critério bicaudal (alpha = 0.05) e teste Kolmogorov-Smirnov contra U(0, 1).
    """
    rng = random.Random(777)
    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    chave_bytes = normalizar_chave_256bits(chave_64)
    msg = "atacar base amanha esperar reforcos norte"
    c2i = MOTOR_OPTIMO_256.cover_to_id

    # 1. Stream Z_256 (m=5000, 85% enviesada)
    p_stream = []
    pass_stream_2t = 0
    for _ in range(num_runs_stream):
        nonce = [rng.randint(0, 255) for _ in range(12)]
        shifts = derivar_deslocamentos_chacha20(chave_bytes, nonce, amostras_stream, 256)
        cnt = [0] * 256
        for s in shifts:
            p_idx = 0 if rng.random() < 0.85 else 3
            cnt[(p_idx + s) & 0xFF] += 1
        exp = amostras_stream / 256.0
        chi2 = sum(((c - exp) ** 2) / exp for c in cnt)
        p = chi2_p_value(chi2, 255)
        p_stream.append(p)
        if 0.025 <= p <= 0.975:
            pass_stream_2t += 1
    d_s, ks_p_s = ks_uniform_test(p_stream)

    # 2. MSB de Nonce e Tag em N=256 (batches independentes de 2000 pacotes)
    p_nonce_msb, p_tag_msb = [], []
    pass_n_2t = pass_t_2t = 0
    full_cov_n = full_cov_t = 0
    for _ in range(num_runs_msb):
        cnt_n = [0] * 256
        cnt_t = [0] * 256
        for _ in range(amostras_msb):
            nonce = [rng.randint(0, 255) for _ in range(12)]
            pkt = MOTOR_OPTIMO_256.cifrar(msg, chave_64, nonce)
            cnt_n[c2i[pkt[11]]] += 1
            cnt_t[c2i[pkt[-1]]] += 1
        if all(c > 0 for c in cnt_n):
            full_cov_n += 1
        if all(c > 0 for c in cnt_t):
            full_cov_t += 1
        exp = amostras_msb / 256.0
        pn = chi2_p_value(sum(((c - exp) ** 2) / exp for c in cnt_n), 255)
        pt = chi2_p_value(sum(((c - exp) ** 2) / exp for c in cnt_t), 255)
        p_nonce_msb.append(pn)
        p_tag_msb.append(pt)
        if 0.025 <= pn <= 0.975:
            pass_n_2t += 1
        if 0.025 <= pt <= 0.975:
            pass_t_2t += 1
    d_n, ks_p_n = ks_uniform_test(p_nonce_msb)
    d_t, ks_p_t = ks_uniform_test(p_tag_msb)

    return {
        "z256_stream": {
            "runs": num_runs_stream,
            "pass_two_tailed_95": pass_stream_2t,
            "mean_p": sum(p_stream) / num_runs_stream,
            "ks_D": d_s,
            "ks_p": ks_p_s,
        },
        "z256_nonce_msb": {
            "runs": num_runs_msb,
            "pass_two_tailed_95": pass_n_2t,
            "full_256_coverage_runs": full_cov_n,
            "mean_p": sum(p_nonce_msb) / num_runs_msb,
            "ks_D": d_n,
            "ks_p": ks_p_n,
        },
        "z256_tag_msb": {
            "runs": num_runs_msb,
            "pass_two_tailed_95": pass_t_2t,
            "full_256_coverage_runs": full_cov_t,
            "mean_p": sum(p_tag_msb) / num_runs_msb,
            "ks_D": d_t,
            "ks_p": ks_p_t,
        },
    }


# ------------------------------------------------------------------------------
# 3B. SUBCONJUNTO CORE NIST SP 800-22 REV. 1A (1,000,000 BITS EM PYTHON PURO)
# ------------------------------------------------------------------------------

_TRANS_LUT = [((x ^ (x >> 1)) & 0x7F).bit_count() for x in range(256)]
_BYTE_RUN_LUT = []
for _x in range(256):
    _bs = f"{_x:08b}"
    _pref = len(_bs) - len(_bs.lstrip("1"))
    _suff = len(_bs) - len(_bs.rstrip("1"))
    _mx = max((len(seg) for seg in _bs.split("0")), default=0)
    _BYTE_RUN_LUT.append((_pref, _mx, _suff))


def _nist_eval_single_sequence(cipher_bytes: list[int], block_bytes_sec22: int = 2500) -> dict[str, dict[str, float | bool]]:
    """Avalia Secções 2.1, 2.2 (M = 8*block_bytes_sec22), 2.3 e 2.4 (M = 10,000) da NIST SP 800-22 Rev. 1a."""
    num_bytes = len(cipher_bytes)
    num_bits = num_bytes * 8

    # 2.1 Frequency (Monobit)
    ones = sum(b.bit_count() for b in cipher_bytes)
    s_obs = abs(2 * ones - num_bits) / math.sqrt(num_bits)
    p_monobit = math.erfc(s_obs / math.sqrt(2.0))

    # 2.2 Block Frequency (default M = 20,000 bits => N = 50 < 100, M > 0.01*n conforme Sec. 2.2.7)
    m_bits = block_bytes_sec22 * 8
    n_blocks = num_bytes // block_bytes_sec22
    chi2_blk = 0.0
    for i in range(0, n_blocks * block_bytes_sec22, block_bytes_sec22):
        blk_ones = sum(b.bit_count() for b in cipher_bytes[i:i + block_bytes_sec22])
        diff = (blk_ones / m_bits) - 0.5
        chi2_blk += diff * diff
    chi2_blk *= 4.0 * m_bits
    p_block_freq = chi2_p_value(chi2_blk, n_blocks)

    # 2.3 Runs
    pi = ones / num_bits
    if abs(pi - 0.5) >= 2.0 / math.sqrt(num_bits):
        p_runs = 0.0
        v_obs = 0
    else:
        v_obs = 1
        prev_lsb = cipher_bytes[0] & 1
        v_obs += _TRANS_LUT[cipher_bytes[0]]
        for b in cipher_bytes[1:]:
            v_obs += _TRANS_LUT[b] + ((b >> 7) ^ prev_lsb)
            prev_lsb = b & 1
        num = abs(v_obs - 2.0 * num_bits * pi * (1.0 - pi))
        den = 2.0 * math.sqrt(2.0 * num_bits) * pi * (1.0 - pi)
        p_runs = math.erfc(num / den)

    # 2.4 Longest Run of Ones in a Block (M = 10,000 bits = 1,250 B, K = 6, N = 75)
    blk_b = 1250
    n_lr = 75
    probs_lr = (0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727)
    bins = [0] * 7
    lut = _BYTE_RUN_LUT
    for blk_idx in range(n_lr):
        start = blk_idx * blk_b
        max_run = 0
        cur_run = 0
        for b in cipher_bytes[start:start + blk_b]:
            if b == 0xFF:
                cur_run += 8
                if cur_run > max_run:
                    max_run = cur_run
            elif b == 0:
                cur_run = 0
            else:
                pref, mx, suff = lut[b]
                if cur_run + pref > max_run:
                    max_run = cur_run + pref
                if mx > max_run:
                    max_run = mx
                cur_run = suff
        if max_run <= 10:
            bins[0] += 1
        elif max_run >= 16:
            bins[6] += 1
        else:
            bins[max_run - 10] += 1
    chi2_lr = sum(((bins[i] - n_lr * probs_lr[i]) ** 2) / (n_lr * probs_lr[i]) for i in range(7))
    p_longest_run = chi2_p_value(chi2_lr, 6)

    return {
        "monobit_frequency": {"statistic": s_obs, "p_value": p_monobit, "pass": p_monobit >= 0.01},
        "block_frequency_m20000": {"statistic": chi2_blk, "p_value": p_block_freq, "pass": p_block_freq >= 0.01},
        "runs": {"statistic": float(v_obs), "p_value": p_runs, "pass": p_runs >= 0.01},
        "longest_run_m10000": {"statistic": chi2_lr, "p_value": p_longest_run, "pass": p_longest_run >= 0.01},
    }


def teste_nist_sp800_22_core(num_bits: int = 1_000_000, num_sequences: int = 55) -> dict:
    """
    Executa 4 testes canónicos NIST SP 800-22 Rev. 1a (Secções 2.1–2.4) conforme Secções 4.2.1 e 4.2.2:
      - m = 55 sequências independentes de n = 1,000,000 bits cada (total 55 Mbits);
      - Block Frequency com M = 20,000 bits (N = 50 < 100 e M = 0.02*n > 0.01*n, Sec. 2.2.7);
      - Proporção de aprovação (p >= 0.01; limiar NIST para m=55: >= 0.9497, i.e. 53/55);
      - Uniformidade de 2.ª ordem P_T via qui-quadrado em 10 decis (df=9, aprovação P_T >= 0.0001).
    """
    num_bytes = num_bits // 8
    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    chave_bytes = normalizar_chave_256bits(chave_64)
    rng = random.Random(2026)

    keys = ("monobit_frequency", "block_frequency_m20000", "runs", "longest_run_m10000")
    p_lists: dict[str, list[float]] = {k: [] for k in keys}
    for seq_idx in range(num_sequences):
        nonce = [seq_idx & 0xFF, (seq_idx >> 8) & 0xFF, 43, 77, 99, 12, 84, 53, 21, 65, 33, 90]
        shifts = derivar_deslocamentos_chacha20(chave_bytes, nonce, num_bytes, 256)
        # Plaintext fortemente enviesado (85% índice 0, 15% índice 3) cifrado em Z_256
        cipher_bytes = [((0 if rng.random() < 0.85 else 3) + s) & 0xFF for s in shifts]
        res = _nist_eval_single_sequence(cipher_bytes, block_bytes_sec22=2500)
        for k in keys:
            p_lists[k].append(res[k]["p_value"])

    # Critério NIST Sec. 4.2.1: p_hat - 3*sqrt(p_hat*(1-p_hat)/m) com p_hat = 1 - alpha = 0.99
    min_prop = 0.99 - 3.0 * math.sqrt(0.99 * 0.01 / num_sequences)
    summary = {"num_sequences": num_sequences, "bits_per_sequence": num_bits, "min_proportion_threshold": min_prop}
    for k in keys:
        ps = p_lists[k]
        passed = sum(1 for p in ps if p >= 0.01)
        prop = passed / num_sequences
        deciles = [0] * 10
        for p in ps:
            idx = 9 if p >= 1.0 else int(p * 10.0)
            deciles[idx] += 1
        exp_bin = num_sequences / 10.0
        chi2_u = sum(((c - exp_bin) ** 2) / exp_bin for c in deciles)
        p_t = chi2_p_value(chi2_u, 9)
        summary[k] = {
            "passed": passed,
            "total": num_sequences,
            "proportion": prop,
            "proportion_pass": prop >= min_prop,
            "uniformity_chi2": chi2_u,
            "uniformity_P_T": p_t,
            "uniformity_pass": p_t >= 0.0001,
            "first_seq_p": ps[0],
        }
    return summary


# ------------------------------------------------------------------------------
# 4. BENCHMARK DE DESEMPENHO JUSTO (WARMUP + R=30 REPETIÇÕES, MÉDIA ± DP)
# ------------------------------------------------------------------------------

def _medir_repeticoes(fn, qtd_tokens: int, repeticoes: int = 30, warmup: int = 3) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    taxas = []
    lat_us = []
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if dt > 0:
            taxas.append(qtd_tokens / dt)
            lat_us.append((dt * 1e6) / qtd_tokens)
    media_t = sum(taxas) / len(taxas)
    dp_t = math.sqrt(sum((x - media_t) ** 2 for x in taxas) / (len(taxas) - 1))
    media_u = sum(lat_us) / len(lat_us)
    dp_u = math.sqrt(sum((x - media_u) ** 2 for x in lat_us) / (len(lat_us) - 1))
    return {
        "throughput_mean": media_t,
        "throughput_std": dp_t,
        "unit_us_mean": media_u,
        "unit_us_std": dp_u,
    }


def benchmark_desempenho(tamanhos: list[int], repeticoes: int = 30) -> dict[str, dict[int, dict[str, float]]]:
    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    chave_bytes = normalizar_chave_256bits(chave_64)
    nonce = [10, 25, 43, 77, 99, 12, 84, 53, 21, 65, 33, 90]

    perm = {VOCABULARIO[i]: VOCABULARIO[(i + 7) % N] for i in range(N)}
    vig_ids = [PALAVRA_PARA_ID[w] for w in ["norte", "base", "rio"]]

    esquemas = [
        "estatica",
        "vigenere",
        "rc4",
        "chacha20_stream_z256",
        "lexical_aead_z256_enc",
        "lexical_aead_z256_dec",
        "rfc8439_base256_enc",
        "rfc8439_base256_dec",
        "rfc8439_indexed_base256_enc",
        "rfc8439_indexed_base256_dec",
        "rfc8439_packed_base256_enc",
        "rfc8439_packed_base256_dec",
        "rfc8439_indexed_base64_enc",
        "rfc8439_indexed_base64_dec",
    ]
    resultados: dict[str, dict[int, dict[str, float]]] = {k: {} for k in esquemas}

    random.seed(1234)
    for t in tamanhos:
        tokens_teste = [VOCABULARIO[random.randint(0, N - 1)] for _ in range(t)]
        msg_str = " ".join(tokens_teste)
        utf8_bytes = len(msg_str.encode("utf-8"))

        pkt_ours = cifrar_aead_lexical(msg_str, chave_64, nonce)
        pkt_utf8 = cifrar_rfc8439_base256(msg_str, chave_64, nonce)
        pkt_idx = cifrar_rfc8439_indexed_base256(msg_str, chave_64, nonce)
        pkt_pack = cifrar_rfc8439_packed_base256(msg_str, chave_64, nonce)
        pkt_b64 = cifrar_rfc8439_ascii(msg_str, chave_64, nonce, encoding="base64", indexed=True)

        resultados["estatica"][t] = _medir_repeticoes(
            lambda: cifra_substituicao_estatica(tokens_teste, perm), t, repeticoes
        )
        resultados["vigenere"][t] = _medir_repeticoes(
            lambda: cifra_vigenere_codebook(tokens_teste, vig_ids), t, repeticoes
        )
        resultados["rc4"][t] = _medir_repeticoes(
            lambda: cifra_rc4_codebook(tokens_teste, chave_bytes), t, repeticoes
        )
        resultados["chacha20_stream_z256"][t] = _medir_repeticoes(
            lambda: cifra_chacha20_stream_tokens(tokens_teste, chave_bytes, nonce, 256), t, repeticoes
        )
        resultados["lexical_aead_z256_enc"][t] = _medir_repeticoes(
            lambda: cifrar_aead_lexical(msg_str, chave_64, nonce), t, repeticoes
        )
        resultados["lexical_aead_z256_dec"][t] = _medir_repeticoes(
            lambda: decifrar_aead_lexical(pkt_ours, chave_64), t, repeticoes
        )
        resultados["rfc8439_base256_enc"][t] = _medir_repeticoes(
            lambda: cifrar_rfc8439_base256(msg_str, chave_64, nonce), t, repeticoes
        )
        resultados["rfc8439_base256_dec"][t] = _medir_repeticoes(
            lambda: decifrar_rfc8439_base256(pkt_utf8, chave_64), t, repeticoes
        )
        resultados["rfc8439_indexed_base256_enc"][t] = _medir_repeticoes(
            lambda: cifrar_rfc8439_indexed_base256(msg_str, chave_64, nonce), t, repeticoes
        )
        resultados["rfc8439_indexed_base256_dec"][t] = _medir_repeticoes(
            lambda: decifrar_rfc8439_indexed_base256(pkt_idx, chave_64), t, repeticoes
        )
        resultados["rfc8439_packed_base256_enc"][t] = _medir_repeticoes(
            lambda: cifrar_rfc8439_packed_base256(msg_str, chave_64, nonce), t, repeticoes
        )
        resultados["rfc8439_packed_base256_dec"][t] = _medir_repeticoes(
            lambda: decifrar_rfc8439_packed_base256(pkt_pack, chave_64), t, repeticoes
        )
        resultados["rfc8439_indexed_base64_enc"][t] = _medir_repeticoes(
            lambda: cifrar_rfc8439_ascii(msg_str, chave_64, nonce, encoding="base64", indexed=True), t, repeticoes
        )
        resultados["rfc8439_indexed_base64_dec"][t] = _medir_repeticoes(
            lambda: decifrar_rfc8439_ascii(pkt_b64, chave_64, encoding="base64", indexed=True), t, repeticoes
        )
        for esq in ("lexical_aead_z256_enc", "rfc8439_base256_enc", "rfc8439_indexed_base256_enc"):
            resultados[esq][t]["utf8_bytes_per_token"] = utf8_bytes / t

    # Aliases para compatibilidade
    resultados["lexical_aead_z256"] = resultados["lexical_aead_z256_enc"]
    resultados["rfc8439_base256"] = resultados["rfc8439_base256_enc"]
    return resultados


def executar_bateria_estatistica():
    print("=" * 84)
    print(" BATERIA DE AVALIAÇÃO CRIPTOGRÁFICA EMPÍRICA (LEXICAL AEAD Z_256 & Z_20 VS BASELINES)")
    print("=" * 84)

    # 0. Validação Integral RFC 8439
    ok_232 = validar_vetor_rfc8439()
    ok_252 = validar_vetor_poly1305_rfc8439()
    ok_282 = validar_vetor_aead_rfc8439_secao282()
    assert ok_232 and ok_252 and ok_282
    print("\n[+] 0. VALIDAÇÃO INTEGRAL IETF RFC 8439 (2.3.2 [64B], 2.5.2, 2.8.2 [114B+16B]): CONFORME (OK)")

    # 0B. Caracterização do Léxico de Cobertura V_cover (N=256)
    lex_stats = caracterizar_lexico_cobertura(VOCABULARIO_COBERTURA_256)
    print(f" -> V_cover (N={lex_stats['size']}): len={lex_stats['min_len']}..{lex_stats['max_len']} "
          f"(mean={lex_stats['mean_len']:.2f} ± {lex_stats['std_len']:.2f} chars), "
          f"alphabet={lex_stats['alphabet_size']} lowercase ASCII letters, zero_ws={lex_stats['zero_whitespace']}")

    # 1. Avalanche Effect (Hamming) + Matriz SAC Completa (96x512) + Avalanche Lexical AEAD
    print("\n[+] 1. AVALANCHE EFFECT (n=300), MATRIZ SAC (96x512, rep=100) E AVALANCHE LEXICAL AEAD")
    av_key = teste_avalanche_chacha20(300)
    av_nonce = teste_avalanche_nonce_chacha20(300)
    sac_mat = teste_sac_matriz_nonce(rep_por_bit=100)
    av_aead = teste_avalanche_aead_lexical(trials=200, msg_len=60)
    print(f" -> Key (256-bit)  : {av_key['media_bits']:.2f} ± {av_key['desvio_padrao']:.2f} bits "
          f"({av_key['percentual']:.2f}%) | t = {av_key['t_stat']:+.3f} | p = {av_key['p_value']:.3f}")
    print(f" -> Nonce (96-bit) : {av_nonce['media_bits']:.2f} ± {av_nonce['desvio_padrao']:.2f} bits "
          f"({av_nonce['percentual']:.2f}%) | t = {av_nonce['t_stat']:+.3f} | p = {av_nonce['p_value']:.3f}")
    print(f" -> SAC 96x512 mat : mean={sac_mat['mean_p']:.4f}, std={sac_mat['std_p']:.4f} "
          f"(ideal={sac_mat['ideal_std_p']:.4f}), range=[{sac_mat['min_p']:.2f},{sac_mat['max_p']:.2f}], "
          f"in_95%_band={sac_mat['frac_within_95_band_pct']:.2f}%")
    print(f" -> AEAD PT flip   : CT={av_aead['pt_flip_ct_tok_pct']:.2f}% tok, Tag={av_aead['pt_flip_tag_tok_pct']:.2f}% tok ({av_aead['pt_flip_tag_bit_pct']:.2f}% bits)")
    print(f" -> AEAD Nonce flip: CT={av_aead['nonce_flip_ct_tok_pct']:.2f}% tok, Tag={av_aead['nonce_flip_tag_tok_pct']:.2f}% tok ({av_aead['nonce_flip_tag_bit_pct']:.2f}% bits)")

    # 2. Entropia, Chi-Square e Autocorrelação sob Texto Altamente Enviesado (Bernoulli p=0.85, N=20, RS=True)
    print("\n[+] 2. DISPERSÃO E INDEPENDÊNCIA TEMPORAL SOB TEXTO BERNOULLI(0.85) (5,000 tokens, seed=99, N=20)")
    tamanho_amostra = 5000
    random.seed(99)
    tokens_vies = ["atacar" if random.random() < 0.85 else "base" for _ in range(tamanho_amostra)]
    cnt_atacar = tokens_vies.count("atacar")
    cnt_base = tamanho_amostra - cnt_atacar
    print(f" -> Realização Bernoulli(0.85): atacar={cnt_atacar} ({cnt_atacar/tamanho_amostra*100:.2f}%), base={cnt_base} ({cnt_base/tamanho_amostra*100:.2f}%)")
    msg_vies = " ".join(tokens_vies)

    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    chave_bytes = normalizar_chave_256bits(chave_64)
    nonce = [10, 25, 43, 77, 99, 12, 84, 53, 21, 65, 33, 90]
    perm = {VOCABULARIO[i]: VOCABULARIO[(i + 7) % N] for i in range(N)}
    vig_ids = [PALAVRA_PARA_ID[w] for w in ["norte", "base", "rio"]]

    perfis_disp = [
        ("Biased Plaintext", tokens_vies),
        ("Static Substitution", cifra_substituicao_estatica(tokens_vies, perm)),
        ("Vigenere (L=3)", cifra_vigenere_codebook(tokens_vies, vig_ids)),
        ("RC4 Stream Codebook", cifra_rc4_codebook(tokens_vies, chave_bytes)),
        ("ChaCha20 Z_20 (RS)", cifrar_com_chacha20(msg_vies, chave_64, nonce, rejection_sampling=True)),
    ]

    ent_max = math.log2(N)
    limite_r1 = 1.96 / math.sqrt(tamanho_amostra)
    print(f" -> Teto H_max = {ent_max:.4f} bits | E[Chi2 | H0] = {N - 1}.0 | Limite |r1| (95%) < {limite_r1:.4f}")
    tabela_disp = {}
    for nome, seq in perfis_disp:
        h = calcular_entropia_shannon(seq)
        eta = (h / ent_max) * 100.0
        chi2, _, p_val = teste_qui_quadrado(seq, N)
        r1 = teste_autocorrelacao_serial(seq, 1)
        tabela_disp[nome] = {
            "H": h, "eta": eta, "chi2": chi2,
            "p_value": p_val, "p_two_tailed": chi2_two_tailed_p(p_val), "r1": r1,
        }
        p_str = "< 1e-100" if p_val < 1e-100 else f"{p_val:.3f}"
        print(f" -> {nome:<22}: H={h:.4f} ({eta:6.2f}%) | Chi2={chi2:8.1f} | p_up={p_str:<8} | r1={r1:+.4f}")

    seq_chacha20 = perfis_disp[-1][1]
    bigram_res = teste_bigramas_independencia(seq_chacha20, N)
    print(f" -> Bigramas Z_20 (invariante a permutação): Chi2={bigram_res['chi2']:.1f} (df={bigram_res['df']}, p_up={bigram_res['p_value']:.3f}, p_2t={bigram_res['p_two_tailed']:.3f})")

    # 3. Escalabilidade de Vocabulário
    print("\n[+] 3. ESCALABILIDADE DE LÉXICO (N = 16, 20 [Naive vs RS], 64, 128, 256)")
    escala = teste_escalabilidade_vocabulario(5000)
    for row in escala:
        print(f" -> {row['label']:<21}: H={row['entropia_empirica']:.4f}/{row['entropia_maxima']:.4f} "
              f"| Chi2={row['chi_quadrado']:6.1f} (df={row['df']:3d}, p_up={row['p_value']:.3f}, p_2t={row['p_two_tailed']:.3f}) "
              f"| Δp={row['delta_p']:.2e} | TVD={row['tvd']:.2e}")

    # 4. Auditoria de Viés MSB (N=20 vs N=256) + Réplicas Multi-Seed (uniformidade de p-values)
    print("\n[+] 4. AUDITORIA DE DISTINGUIDOR MSB (2,000 pacotes, seed=2026) + MULTI-SEED KS")
    msb = teste_vies_msb_preambulo_tag(2000)
    for k, v in msb.items():
        p_str = "< 1e-100" if v["p_value"] < 1e-100 else f"{v['p_value']:.3f} (2t={v.get('p_two_tailed', 0.0):.3f})"
        print(f" -> {k:<16}: Cobertura = {v['unique_observed']:3d}/{v['vocab_size']:3d} termos | Chi2 = {v['chi_sq']:8.1f} | p_up = {p_str}")
    multiseed = teste_multiseed_uniformidade(num_runs_stream=50, num_runs_msb=30)
    for k, v in multiseed.items():
        print(f" -> Multi-seed {k:<14}: pass_95%_2t={v['pass_two_tailed_95']}/{v['runs']}, mean_p={v['mean_p']:.3f}, KS D={v['ks_D']:.3f} (p={v['ks_p']:.3f})")

    # 4B. Subconjunto NIST SP 800-22 (55 x 1,000,000 bits = 55 Mbits, M=20,000) + Multi-Lag & Ljung-Box
    print("\n[+] 4B. NIST SP 800-22 REV. 1A CORE SUBSET (55 x 1,000,000 bits = 55 Mbits Z_256) & LJUNG-BOX")
    nist = teste_nist_sp800_22_core(1_000_000, num_sequences=55)
    for nome_t in ("monobit_frequency", "block_frequency_m20000", "runs", "longest_run_m10000"):
        rt = nist[nome_t]
        status = "PASS" if (rt["proportion_pass"] and rt["uniformity_pass"]) else "FAIL"
        print(f" -> NIST {nome_t:<22}: prop={rt['passed']}/{rt['total']} ({rt['proportion']:.4f}) | "
              f"P_T={rt['uniformity_P_T']:.4f} (chi2={rt['uniformity_chi2']:.2f}) [{status}]")
    multi_lag = {f"r_{k}": teste_autocorrelacao_serial(seq_chacha20, k) for k in range(1, 11)}
    max_abs_rk = max(abs(v) for v in multi_lag.values())
    ljung = teste_ljung_box([multi_lag[f"r_{k}"] for k in range(1, 11)], tamanho_amostra)
    print(f" -> Multi-Lag r1..r10: max |r_k| = {max_abs_rk:.4f} (95%: 0.0277, Bonf.: 0.0397) | Ljung-Box Q(10)={ljung['Q']:.2f} (p={ljung['p_value']:.3f})")

    # 5. Benchmark de Throughput (R=30 repetições, cifragem e decifragem + baselines justas)
    print("\n[+] 5. BENCHMARK DE THROUGHPUT (R=30 repetições após warmup=3, time.perf_counter, média ± DP)")
    tamanhos = [50, 500, 2000]
    bench = benchmark_desempenho(tamanhos, repeticoes=30)
    ordem_print = [
        "estatica", "vigenere", "rc4", "chacha20_stream_z256",
        "rfc8439_base256_enc", "rfc8439_base256_dec",
        "rfc8439_indexed_base256_enc", "rfc8439_indexed_base256_dec",
        "rfc8439_packed_base256_enc", "rfc8439_packed_base256_dec",
        "rfc8439_indexed_base64_enc", "rfc8439_indexed_base64_dec",
        "lexical_aead_z256_enc", "lexical_aead_z256_dec",
    ]
    for t in tamanhos:
        print(f" -> Amostra {t} tokens operacionais:")
        for esq in ordem_print:
            m = bench[esq][t]
            print(f"    - {esq:<28}: {m['throughput_mean']:>11,.0f} ± {m['throughput_std']:>9,.0f} tok/s "
                  f"({m['unit_us_mean']:.2f} ± {m['unit_us_std']:.2f} µs/tok)")

    out_path = Path(__file__).resolve().parent / "resultado_benchmark.json"
    payload_json = {
        "rfc8439_valid": {"sec_2_3_2_full64B": ok_232, "sec_2_5_2": ok_252, "sec_2_8_2_full": ok_282},
        "cover_lexicon_stats": lex_stats,
        "sac": {"key": av_key, "nonce": av_nonce, "nonce_matrix_96x512": sac_mat, "lexical_aead_avalanche": av_aead},
        "dispersion_input_counts": {"atacar": cnt_atacar, "base": cnt_base, "seed": 99},
        "dispersion_n20": tabela_disp,
        "bigram_independence_n20": bigram_res,
        "multi_lag_autocorr": {"lags": multi_lag, "max_abs_r": max_abs_rk, "ljung_box": ljung},
        "scaling": escala,
        "msb_audit": msb,
        "multiseed_uniformity": multiseed,
        "nist_sp800_22_55x1m_bits": nist,
        "throughput": bench,
    }
    out_path.write_text(json.dumps(payload_json, indent=2), encoding="utf-8")
    print(f"\n[OK] Relatório estatístico salvo em '{out_path.name}'.")


if __name__ == "__main__":
    executar_bateria_estatistica()
