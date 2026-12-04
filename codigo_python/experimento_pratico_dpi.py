# ==============================================================================
# EXPERIMENTO EMPÍRICO: SIMULAÇÃO DE FILTROS HEURÍSTICOS DE PERÍMETRO (DPI)
# E RESISTÊNCIA ANTI-ADULTERAÇÃO (LEXICAL AEAD Z_256 VS BASELINES)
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
    MOTOR_OPTIMO_256,
    MOTOR_TATICO_20,
    normalizar_chave_256bits,
    chacha20_block,
    derivar_chave_poly1305,
    cifrar_aead_lexical,
    decifrar_aead_lexical,
    cifrar_rfc8439_base256,
    cifrar_rfc8439_indexed_base256,
    cifrar_rfc8439_packed_base256,
    cifrar_rfc8439_ascii,
)
from poly1305 import poly1305_mac, construir_mac_data_rfc8439

WATCHLIST_OPERACIONAL = {"atacar", "evacuar", "reforcos", "combustivel", "recuar", "urgente"}
DICIONARIO_VALIDO = set(VOCABULARIO) | set(VOCABULARIO_COBERTURA_256)


# ------------------------------------------------------------------------------
# FILTROS HEURÍSTICOS DE INSPEÇÃO DE PERÍMETRO (SIMULAÇÃO STATELESS)
# ------------------------------------------------------------------------------

def calcular_entropia_bytes(payload_bytes: bytes) -> float:
    """Entropia de Shannon a nível de byte (0 a 8 bits/byte)."""
    if not payload_bytes:
        return 0.0
    contagens = [0] * 256
    for b in payload_bytes:
        contagens[b] += 1
    total = len(payload_bytes)
    return -sum((c / total) * math.log2(c / total) for c in contagens if c > 0)


def calcular_taxa_caracteres_imprimiveis(payload_bytes: bytes) -> float:
    """Proporção de caracteres ASCII imprimíveis (0x20..0x7E + whitespace)."""
    if not payload_bytes:
        return 0.0
    imprimiveis = sum(1 for b in payload_bytes if 32 <= b <= 126 or b in (9, 10, 13))
    return imprimiveis / len(payload_bytes)


def dpi_inspecao_heuristica(payload_bytes: bytes) -> dict[str, bool]:
    """
    Avalia quatro regras heurísticas stateless de perímetro:
      - F1 (Entropia de byte): H_b >= 6.8 bits/byte
      - F2 (Binário / não-imprimível): rho_print < 85%
      - F3 (Watchlist IDS de palavras-chave): presença de termos táticos sensíveis
      - F4 (Validação lexical / dicionário): qualquer token fora do dicionário alfabético
           (isola o nicho entre armaduras ASCII Base64/Base32/Hex e codificação lexical)
    """
    alerta_entropia = calcular_entropia_bytes(payload_bytes) >= 6.8
    alerta_binario = calcular_taxa_caracteres_imprimiveis(payload_bytes) < 0.85
    try:
        texto_raw = payload_bytes.decode("ascii")
        tokens = texto_raw.lower().split()
        alerta_watchlist = any(w in WATCHLIST_OPERACIONAL for w in tokens)
        alerta_lexical = (len(tokens) == 0) or any(w not in DICIONARIO_VALIDO for w in tokens)
    except UnicodeDecodeError:
        alerta_watchlist = False
        alerta_lexical = True

    sinal_f13 = alerta_entropia or alerta_binario or alerta_watchlist
    return {
        "alerta_entropia": alerta_entropia,
        "alerta_binario": alerta_binario,
        "alerta_watchlist": alerta_watchlist,
        "alerta_lexical": alerta_lexical,
        "sinalizado_total": sinal_f13,
        "sinalizado_f1_f4": sinal_f13 or alerta_lexical,
    }


# ------------------------------------------------------------------------------
# GERADORES DE CORPUS E TRÁFEGO
# ------------------------------------------------------------------------------

FRASES_CURTAS = [
    "atacar base amanha esperar reforcos norte",
    "recuar posicao porto evacuar urgente sul",
    "proteger combustivel suprimentos confirmado ponte noite",
    "cancelar posicao esperar reforcos base rio",
    "urgente evacuar porto amanha proteger combustivel",
    "confirmado atacar norte suprimentos reforcos base",
    "esperar reforcos noite posicao proteger ponte",
    "recuar sul evacuar base cancelar amanha",
]


def gerar_mensagem_operacional(num_palavras: int) -> str:
    """Gera mensagem operacional sintética com comprimento controlado."""
    if num_palavras == 6:
        return random.choice(FRASES_CURTAS)
    blocos = []
    while len(blocos) < num_palavras:
        blocos.extend(random.choice(FRASES_CURTAS).split())
    return " ".join(blocos[:num_palavras])


def gerar_pacote_rfc8439_binario(chave_bytes: list[int], nonce_bytes: list[int], msg_str: str) -> bytes:
    """Gera pacote binário RFC 8439 ChaCha20-Poly1305 completo: Nonce(12B) || CT || Tag(16B)."""
    dados = list(msg_str.encode("utf-8"))
    keystream = []
    c = 1
    while len(keystream) < len(dados):
        keystream.extend(chacha20_block(chave_bytes, c, nonce_bytes))
        c += 1
    ct_bytes = [b ^ k for b, k in zip(dados, keystream[:len(dados)])]
    otk = derivar_chave_poly1305(chave_bytes, nonce_bytes)
    mac_data = construir_mac_data_rfc8439([], ct_bytes)
    tag = poly1305_mac(mac_data, otk)
    return bytes(nonce_bytes + ct_bytes + tag)


def executar_regime(nome_regime: str, num_palavras: int, amostras: int, chave_64: str, chave_bytes: list[int]) -> dict:
    perfis_nomes = [
        "Plaintext Tactical",
        "Raw RFC 8439 Binary",
        "RFC 8439 (UTF-8) + Base64",
        "RFC 8439 (Indexed 1B) + Base64",
        "RFC 8439 (Indexed 1B) + Base32",
        "RFC 8439 (Indexed 1B) + Hex",
        "Lexical AEAD Z_20 (Legacy)",
        "RFC 8439 + Base-256 Cover",
        "RFC 8439 (Indexed 1B) + Base-256",
        "RFC 8439 (Bit-Packed) + Base-256",
        "Lexical AEAD Z_256 (Ours)",
    ]
    acum = {
        p: {
            "entropia": [],
            "imprimivel": [],
            "f1_entropia": 0,
            "f2_binario": 0,
            "f3_watchlist": 0,
            "f4_lexical": 0,
            "sinalizado_total": 0,
            "sinalizado_f1_f4": 0,
            "bytes_total": 0,
            "tokens_total": 0,
            "latencia_us": [],
        }
        for p in perfis_nomes
    }

    for _ in range(amostras):
        msg = gerar_mensagem_operacional(num_palavras)
        nonce = [random.randint(0, 255) for _ in range(12)]

        # 1. Plaintext Tactical
        t0 = time.perf_counter_ns()
        pkt_plain = msg.encode("utf-8")
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["Plaintext Tactical"], pkt_plain, num_palavras, lat)

        # 2. Raw RFC 8439 Binary
        t0 = time.perf_counter_ns()
        pkt_bin = gerar_pacote_rfc8439_binario(chave_bytes, nonce, msg)
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["Raw RFC 8439 Binary"], pkt_bin, 0, lat)

        # 3. RFC 8439 (UTF-8) + Base64
        t0 = time.perf_counter_ns()
        pkt_u_b64 = cifrar_rfc8439_ascii(msg, chave_64, nonce, encoding="base64", indexed=False)
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 (UTF-8) + Base64"], pkt_u_b64, 0, lat)

        # 4. RFC 8439 (Indexed 1B) + Base64
        t0 = time.perf_counter_ns()
        pkt_i_b64 = cifrar_rfc8439_ascii(msg, chave_64, nonce, encoding="base64", indexed=True)
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 (Indexed 1B) + Base64"], pkt_i_b64, 0, lat)

        # 5. RFC 8439 (Indexed 1B) + Base32
        t0 = time.perf_counter_ns()
        pkt_i_b32 = cifrar_rfc8439_ascii(msg, chave_64, nonce, encoding="base32", indexed=True)
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 (Indexed 1B) + Base32"], pkt_i_b32, 0, lat)

        # 6. RFC 8439 (Indexed 1B) + Hex
        t0 = time.perf_counter_ns()
        pkt_i_hex = cifrar_rfc8439_ascii(msg, chave_64, nonce, encoding="hex", indexed=True)
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 (Indexed 1B) + Hex"], pkt_i_hex, 0, lat)

        # 7. Lexical AEAD Z_20 (Legacy Tactical Vocab)
        t0 = time.perf_counter_ns()
        toks_20 = MOTOR_TATICO_20.cifrar(msg, chave_64, nonce)
        pkt_20 = " ".join(toks_20).encode("ascii")
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["Lexical AEAD Z_20 (Legacy)"], pkt_20, len(toks_20), lat)

        # 8. RFC 8439 (UTF-8) + Base-256 Cover
        t0 = time.perf_counter_ns()
        toks_b256 = cifrar_rfc8439_base256(msg, chave_64, nonce)
        pkt_b256 = " ".join(toks_b256).encode("ascii")
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 + Base-256 Cover"], pkt_b256, len(toks_b256), lat)

        # 9. Fair apples-to-apples baseline: RFC 8439 (Indexed 1B) + Base-256 Cover
        t0 = time.perf_counter_ns()
        toks_idx = cifrar_rfc8439_indexed_base256(msg, chave_64, nonce)
        pkt_idx = " ".join(toks_idx).encode("ascii")
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 (Indexed 1B) + Base-256"], pkt_idx, len(toks_idx), lat)

        # 10. Compressed baseline: RFC 8439 (Bit-Packed base-20) + Base-256 Cover
        t0 = time.perf_counter_ns()
        toks_pack = cifrar_rfc8439_packed_base256(msg, chave_64, nonce)
        pkt_pack = " ".join(toks_pack).encode("ascii")
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["RFC 8439 (Bit-Packed) + Base-256"], pkt_pack, len(toks_pack), lat)

        # 11. Proposed: Lexical AEAD Z_256 (Decoupled Benign Cover Lexicon)
        t0 = time.perf_counter_ns()
        toks_256 = cifrar_aead_lexical(msg, chave_64, nonce)
        pkt_256 = " ".join(toks_256).encode("ascii")
        lat = (time.perf_counter_ns() - t0) / 1000.0
        _registar(acum["Lexical AEAD Z_256 (Ours)"], pkt_256, len(toks_256), lat)

    resumo = {}
    print(f"\n--- {nome_regime} ({num_palavras} palavras/msg, {amostras} pacotes/perfil) ---")
    print(
        f"{'Perfil':<33} | {'H_b':>6} | {'Print%':>6} | {'Size(B)':>7} | {'Tok':>4} | "
        f"{'F1':>5} | {'F2':>5} | {'F3':>5} | {'F4':>5} | {'Ev1-3':>6} | {'Ev1-4':>6} | {'Lat(us)':>7}"
    )
    print("-" * 126)

    for nome in perfis_nomes:
        d = acum[nome]
        media_h = sum(d["entropia"]) / amostras
        media_p = (sum(d["imprimivel"]) / amostras) * 100.0
        tam_b = d["bytes_total"] / amostras
        tam_t = d["tokens_total"] / amostras
        f1 = (d["f1_entropia"] / amostras) * 100.0
        f2 = (d["f2_binario"] / amostras) * 100.0
        f3 = (d["f3_watchlist"] / amostras) * 100.0
        f4 = (d["f4_lexical"] / amostras) * 100.0
        det = (d["sinalizado_total"] / amostras) * 100.0
        det4 = (d["sinalizado_f1_f4"] / amostras) * 100.0
        evasao = 100.0 - det
        evasao4 = 100.0 - det4
        lat_m = sum(d["latencia_us"]) / amostras

        resumo[nome] = {
            "media_entropia": media_h,
            "media_imprimivel": media_p,
            "tamanho_medio_bytes": tam_b,
            "tokens_medios": tam_t,
            "alerta_f1_entropia_pct": f1,
            "alerta_f2_binario_pct": f2,
            "alerta_f3_watchlist_pct": f3,
            "alerta_f4_lexical_pct": f4,
            "taxa_detecao_total_pct": det,
            "taxa_evasao_pct": evasao,
            "taxa_evasao_f1_f4_pct": evasao4,
            "latencia_us": lat_m,
        }
        tok_str = f"{tam_t:4.0f}" if tam_t > 0 else "  --"
        print(
            f"{nome:<33} | {media_h:6.4f} | {media_p:5.1f}% | {tam_b:7.1f} | {tok_str} | "
            f"{f1:4.0f}% | {f2:4.0f}% | {f3:4.0f}% | {f4:4.0f}% | {evasao:5.1f}% | {evasao4:5.1f}% | {lat_m:7.1f}"
        )

    return resumo


def _registar(dest: dict, pkt: bytes, num_tokens: int, lat_us: float) -> None:
    h = calcular_entropia_bytes(pkt)
    p = calcular_taxa_caracteres_imprimiveis(pkt)
    r = dpi_inspecao_heuristica(pkt)
    dest["entropia"].append(h)
    dest["imprimivel"].append(p)
    dest["bytes_total"] += len(pkt)
    dest["tokens_total"] += num_tokens
    dest["latencia_us"].append(lat_us)
    if r["alerta_entropia"]:
        dest["f1_entropia"] += 1
    if r["alerta_binario"]:
        dest["f2_binario"] += 1
    if r["alerta_watchlist"]:
        dest["f3_watchlist"] += 1
    if r["alerta_lexical"]:
        dest["f4_lexical"] += 1
    if r["sinalizado_total"]:
        dest["sinalizado_total"] += 1
    if r["sinalizado_f1_f4"]:
        dest["sinalizado_f1_f4"] += 1


def executar_testes_tamper(chave_64: str) -> dict[str, int]:
    """
    Avalia exatamente 1.000 tentativas de adulteração em 7 classes explícitas e sem ambiguidade:
      - 200 mutações de ciphertext (N=256)
      - 200 mutações de preâmbulo de nonce (N=256)
      - 200 mutações de sufixo de tag Poly1305 (N=256)
      - 100 modificações de AAD (N=256)
      - 100 injeções fora do vocabulário OOV (N=256)
      - 100 overflows não-canónicos em N=20 (50 nonce +2^96 + 50 tag +2^128)
      - 100 mutações wire-level de capitalização/espaços em N=256 (50 uppercase + 50 whitespace)
    """
    aad_legit = "canal=tatico;versao=2"
    cont = {
        "ciphertext_n256_rej": 0, "ciphertext_n256_tot": 200,
        "nonce_n256_rej": 0, "nonce_n256_tot": 200,
        "tag_n256_rej": 0, "tag_n256_tot": 200,
        "aad_n256_rej": 0, "aad_n256_tot": 100,
        "oov_n256_rej": 0, "oov_n256_tot": 100,
        "overflow_nonce_2p96_n20_rej": 0, "overflow_nonce_2p96_n20_tot": 50,
        "overflow_tag_2p128_n20_rej": 0, "overflow_tag_2p128_n20_tot": 50,
        "wire_case_n256_rej": 0, "wire_case_n256_tot": 50,
        "wire_whitespace_n256_rej": 0, "wire_whitespace_n256_tot": 50,
    }

    def _expect_reject(fn) -> int:
        try:
            fn()
            return 0
        except ValueError:
            return 1

    for _ in range(200):
        msg = gerar_mensagem_operacional(6)
        nonce = [random.randint(0, 255) for _ in range(12)]
        pkt = cifrar_aead_lexical(msg, chave_64, nonce, dados_associados=aad_legit)

        c1 = list(pkt); idx = random.randint(12, len(c1) - 17)
        c1[idx] = "abacate" if c1[idx] != "abacate" else "abelha"
        cont["ciphertext_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(c1, chave_64, dados_associados=aad_legit))

        c2 = list(pkt); idx = random.randint(0, 11)
        c2[idx] = "abacate" if c2[idx] != "abacate" else "abelha"
        cont["nonce_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(c2, chave_64, dados_associados=aad_legit))

        c3 = list(pkt); idx = random.randint(len(c3) - 16, len(c3) - 1)
        c3[idx] = "abacate" if c3[idx] != "abacate" else "abelha"
        cont["tag_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(c3, chave_64, dados_associados=aad_legit))

    for _ in range(100):
        msg = gerar_mensagem_operacional(6)
        nonce = [random.randint(0, 255) for _ in range(12)]
        pkt = cifrar_aead_lexical(msg, chave_64, nonce, dados_associados=aad_legit)
        cont["aad_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(pkt, chave_64, dados_associados="canal=atacante;versao=2"))
        c_oov = list(pkt); c_oov[random.randrange(len(c_oov))] = "token_fora_vocab"
        cont["oov_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(c_oov, chave_64, dados_associados=aad_legit))

    for _ in range(50):
        msg = gerar_mensagem_operacional(6)
        nonce = [random.randint(0, 255) for _ in range(12)]
        p20 = MOTOR_TATICO_20.cifrar(msg, chave_64, nonce)
        # Nonce + 2^96 em N=20
        val_n = sum(b << (8 * j) for j, b in enumerate(nonce)) + (1 << 96)
        fn_toks = []
        tmp = val_n
        for _ in range(MOTOR_TATICO_20.len_nonce_tokens):
            fn_toks.append(VOCABULARIO[tmp % 20]); tmp //= 20
        cont["overflow_nonce_2p96_n20_rej"] += _expect_reject(lambda: MOTOR_TATICO_20.decifrar(fn_toks + p20[23:], chave_64))
        # Tag + 2^128 em N=20
        tag_raw = MOTOR_TATICO_20.tokens_para_tag(p20[-30:])
        val_t = sum(b << (8 * j) for j, b in enumerate(tag_raw)) + (1 << 128)
        ft_toks = []
        tmp = val_t
        for _ in range(MOTOR_TATICO_20.len_tag_tokens):
            ft_toks.append(VOCABULARIO[tmp % 20]); tmp //= 20
        cont["overflow_tag_2p128_n20_rej"] += _expect_reject(lambda: MOTOR_TATICO_20.decifrar(p20[:-30] + ft_toks, chave_64))

        # Wire-level case e whitespace mutations em N=256
        pkt = cifrar_aead_lexical(msg, chave_64, nonce, dados_associados=aad_legit)
        c_case = list(pkt); pos = random.choice([0, 12, len(pkt) - 1])
        c_case[pos] = c_case[pos].upper()
        cont["wire_case_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(c_case, chave_64, dados_associados=aad_legit))
        wire_ws = " ".join(pkt).replace(" ", "  ", 1)
        cont["wire_whitespace_n256_rej"] += _expect_reject(lambda: decifrar_aead_lexical(wire_ws, chave_64, dados_associados=aad_legit))

    total_rej = sum(v for k, v in cont.items() if k.endswith("_rej"))
    total_tot = sum(v for k, v in cont.items() if k.endswith("_tot"))
    cont["total_rejeitados"] = total_rej
    cont["total_ensaios"] = total_tot
    return cont


def _roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """ROC AUC exata via estatística Mann-Whitney U (maior score = classe positiva AEAD)."""
    combined = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    combined.sort(key=lambda x: x[0])
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    rank_sum = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if combined[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def executar_redteam_zipf(chave_64: str, trials: int = 1000) -> dict:
    """
    Auto-ataque red-team: teste de razão de verosimilhança (LLR, limiar tau = 0.0, priores iguais)
    entre modelo de prosa Zipf (s=1) com ordenação de ranks conhecida e modelo uniforme (N=256).
    Reporta TPR, TNR, acurácia global e ROC AUC.
    """
    cob = VOCABULARIO_COBERTURA_256
    n = len(cob)
    pesos = [1.0 / (r + 1) for r in range(n)]
    z = sum(pesos)
    p_zipf = [w / z for w in pesos]
    # score s = log(P_unif / P_zipf); positivo favorece AEAD uniforme
    log_unif_over_zipf = [-math.log(p_zipf[i] * n) for i in range(n)]
    cum = []
    acc = 0.0
    for p in p_zipf:
        acc += p
        cum.append(acc)

    def amostra_zipf() -> int:
        u = random.random()
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] >= u:
                hi = mid
            else:
                lo = mid + 1
        return lo

    idx_cob = MOTOR_OPTIMO_256.cob_para_id
    res = {}
    for w in (10, 20, 40, 88):
        aead_scores, zipf_scores = [], []
        acertos_aead = 0
        acertos_prosa = 0
        for _ in range(trials):
            msg = gerar_mensagem_operacional(60)
            toks = cifrar_aead_lexical(msg, chave_64, [random.randint(0, 255) for _ in range(12)])
            sc_a = sum(log_unif_over_zipf[idx_cob[t]] for t in toks[:w])
            aead_scores.append(sc_a)
            if sc_a > 0.0:
                acertos_aead += 1
            prosa = [amostra_zipf() for _ in range(w)]
            sc_z = sum(log_unif_over_zipf[i] for i in prosa)
            zipf_scores.append(sc_z)
            if sc_z <= 0.0:
                acertos_prosa += 1
        tpr = acertos_aead / trials * 100.0
        tnr = acertos_prosa / trials * 100.0
        res[str(w)] = {
            "threshold_tau": 0.0,
            "tpr_detecao_aead_pct": tpr,
            "tnr_prosa_pct": tnr,
            "accuracy_pct": 0.5 * (tpr + tnr),
            "roc_auc": _roc_auc(aead_scores, zipf_scores),
        }
    return res


def executar_loopback_udp(chave_64: str, chave_bytes: list[int], num_pkts: int = 300, palavras: int = 60) -> dict:
    """
    Transporte em socket UDP loopback (127.0.0.1, lo0 MTU=16384 B no macOS):
    verifica serialização/receção de 6 perfis e compara comprimento face ao limite Ethernet UDP/IPv4 (1472 B).
    """
    import socket

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    addr = rx.getsockname()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    nomes = [
        "Plaintext Tactical",
        "Raw RFC 8439 Binary",
        "RFC 8439 (Indexed 1B) + Base64",
        "RFC 8439 + Base-256 Cover",
        "RFC 8439 (Indexed 1B) + Base-256",
        "Lexical AEAD Z_256 (Ours)",
    ]
    out = {k: {"recebidos": 0, "sinalizados_f1_f3": 0, "sinalizados_f1_f4": 0, "acima_mtu_1472": 0} for k in nomes}
    random.seed(7)
    for _ in range(num_pkts):
        msg = gerar_mensagem_operacional(palavras)
        nonce = [random.randint(0, 255) for _ in range(12)]
        pkts = {
            "Plaintext Tactical": msg.encode("utf-8"),
            "Raw RFC 8439 Binary": gerar_pacote_rfc8439_binario(chave_bytes, nonce, msg),
            "RFC 8439 (Indexed 1B) + Base64": cifrar_rfc8439_ascii(msg, chave_64, nonce, encoding="base64", indexed=True),
            "RFC 8439 + Base-256 Cover": " ".join(cifrar_rfc8439_base256(msg, chave_64, nonce)).encode("ascii"),
            "RFC 8439 (Indexed 1B) + Base-256": " ".join(cifrar_rfc8439_indexed_base256(msg, chave_64, nonce)).encode("ascii"),
            "Lexical AEAD Z_256 (Ours)": " ".join(cifrar_aead_lexical(msg, chave_64, nonce)).encode("ascii"),
        }
        for nome, pkt in pkts.items():
            tx.sendto(pkt, addr)
            data, _ = rx.recvfrom(65535)
            out[nome]["recebidos"] += 1
            if len(data) > 1472:
                out[nome]["acima_mtu_1472"] += 1
            insp = dpi_inspecao_heuristica(data)
            if insp["sinalizado_total"]:
                out[nome]["sinalizados_f1_f3"] += 1
            if insp["sinalizado_f1_f4"]:
                out[nome]["sinalizados_f1_f4"] += 1
    rx.close()
    tx.close()
    return out


def executar_experimento_dpi(amostras_por_perfil: int = 1000):
    print("=" * 126)
    print(f" SIMULAÇÃO EMPÍRICA DE FILTROS HEURÍSTICOS DPI ({amostras_por_perfil} PACOTES/PERFIL x 11 PERFIS x 2 REGIMES = 22.000 PACOTES)")
    print("=" * 126)

    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    chave_bytes = normalizar_chave_256bits(chave_64)
    random.seed(2026)

    res_curto = executar_regime("REGIME A: Comandos Táticos Curtos", 6, amostras_por_perfil, chave_64, chave_bytes)
    res_longo = executar_regime("REGIME B: Relatórios Operacionais Extensos", 60, amostras_por_perfil, chave_64, chave_bytes)

    redteam = executar_redteam_zipf(chave_64, trials=1000)
    print("\n[+] RED-TEAM: DETETOR LLR ZIPF vs UNIFORME (tau=0.0, rank conhecido, 1.000 ensaios/janela)")
    for w, r in redteam.items():
        print(f" -> W={w:>2}: TPR={r['tpr_detecao_aead_pct']:5.1f}% | TNR={r['tnr_prosa_pct']:5.1f}% | "
              f"Acc={r['accuracy_pct']:5.2f}% | ROC AUC={r['roc_auc']:.5f}")

    loop = executar_loopback_udp(chave_64, chave_bytes, num_pkts=300, palavras=60)
    print("\n[+] TRANSPORTE UDP LOOPBACK (300 datagramas/perfil, 60 palavras; lo0 sem fragmentação real):")
    for nome, r in loop.items():
        print(f" -> {nome:<33}: rx={r['recebidos']} | F1-F3={r['sinalizados_f1_f3']:3d} | "
              f"F1-F4={r['sinalizados_f1_f4']:3d} | >1472B={r['acima_mtu_1472']:3d}")

    tamper = executar_testes_tamper(chave_64)
    print("\n[+] AVALIAÇÃO INTEGRAL DE INTEGRIDADE ANTI-ADULTERAÇÃO (1.000 ENSAIOS, 7 CLASSES EXPLÍCITAS):")
    print(f" -> Ciphertext (N=256)          : {tamper['ciphertext_n256_rej']}/{tamper['ciphertext_n256_tot']}")
    print(f" -> Nonce preamble (N=256)      : {tamper['nonce_n256_rej']}/{tamper['nonce_n256_tot']}")
    print(f" -> Poly1305 tag (N=256)        : {tamper['tag_n256_rej']}/{tamper['tag_n256_tot']}")
    print(f" -> AAD modification (N=256)    : {tamper['aad_n256_rej']}/{tamper['aad_n256_tot']}")
    print(f" -> OOV injection (N=256)       : {tamper['oov_n256_rej']}/{tamper['oov_n256_tot']}")
    print(f" -> Non-canonical +2^96 (N=20)  : {tamper['overflow_nonce_2p96_n20_rej']}/{tamper['overflow_nonce_2p96_n20_tot']}")
    print(f" -> Non-canonical +2^128 (N=20) : {tamper['overflow_tag_2p128_n20_rej']}/{tamper['overflow_tag_2p128_n20_tot']}")
    print(f" -> Wire uppercase (N=256)      : {tamper['wire_case_n256_rej']}/{tamper['wire_case_n256_tot']}")
    print(f" -> Wire double-space (N=256)   : {tamper['wire_whitespace_n256_rej']}/{tamper['wire_whitespace_n256_tot']}")
    print(f" -> TOTAL                       : {tamper['total_rejeitados']}/{tamper['total_ensaios']} "
          f"({tamper['total_rejeitados']/tamper['total_ensaios']*100.0:.1f}%)")

    out_path = Path(__file__).resolve().parent / "resultado_experimento_dpi.json"
    dados_relatorio = {
        "regime_curto_6w": res_curto,
        "regime_extenso_60w": res_longo,
        "tamper_resistance": tamper,
        "redteam_zipf_llr": redteam,
        "udp_loopback_60w": loop,
    }
    out_path.write_text(json.dumps(dados_relatorio, indent=2), encoding="utf-8")
    print(f"\n[OK] Resultados gravados em '{out_path.name}'.")


if __name__ == "__main__":
    executar_experimento_dpi(amostras_por_perfil=1000)
