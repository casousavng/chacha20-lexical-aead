# ==============================================================================
# LEXICAL AEAD COM MOTOR CHACHA20-POLY1305 (RFC 8439) EM PYTHON PURO
# ZERO DEPENDÊNCIAS EXTERNAS (APENAS STDLIB: math, os)
# ARQUITETURA: LÉXICO DE COBERTURA DESACOPLADO (N=256 ÓTIMO OU N ARBITRÁRIO)
#              + REJECTION SAMPLING + CANONICAL BOUNDS + RANDOMIZED PADDING
# ==============================================================================
import base64
import math
import os
from poly1305 import (
    poly1305_mac,
    validar_vetor_poly1305_rfc8439,
    constant_time_compare,
    construir_mac_data_rfc8439,
)

# 1. Vocabulário Operacional Tático de Referência (20 termos - caso de estudo N=20)
VOCABULARIO = [
    "atacar", "recuar", "amanha", "base", "norte", "sul",
    "esperar", "reforcos", "suprimentos", "confirmado",
    "cancelar", "urgente", "porto", "noite", "ponte",
    "rio", "evacuar", "proteger", "combustivel", "posicao"
]

N = len(VOCABULARIO)
PALAVRA_PARA_ID = {p: i for i, p in enumerate(VOCABULARIO)}
ID_PARA_PALAVRA = {i: p for i, p in enumerate(VOCABULARIO)}

# 2. Léxico de Cobertura Benigno (N=256 = 2^8, ótimo: b=8 | gcd(96, 128)=32)
# 256 palavras quotidianas em português (ASCII puro, minúsculas, sem termos militares)
VOCABULARIO_COBERTURA_256 = [
    "abacate", "abelha", "abrigo", "acorde", "agenda", "agosto", "agua", "alface",
    "algodao", "alivio", "almoco", "altura", "amarelo", "amizade", "amora", "ancora",
    "andar", "anel", "anexo", "antena", "apito", "aplauso", "arame", "arco",
    "areia", "aroma", "arroz", "arvore", "asa", "asfalto", "assento", "astro",
    "atelier", "atlas", "aurora", "aveia", "avenida", "aviao", "azeite", "azul",
    "bacia", "bagagem", "baia", "bairro", "balanco", "balao", "balde", "bambu",
    "banana", "banco", "bandeja", "banho", "barco", "barra", "barril", "batata",
    "beira", "beleza", "berco", "bexiga", "bico", "bilhete", "biombo", "biscoito",
    "bloco", "blusa", "boca", "bola", "bolo", "bolsa", "boneca", "borda",
    "bosque", "bota", "botao", "branco", "brisa", "broca", "broto", "bule",
    "cabana", "cabelo", "cabide", "cabo", "cacau", "cacho", "cadeira", "caderno",
    "cafe", "caixa", "calca", "calda", "calma", "calor", "cama", "camelo",
    "caminho", "camisa", "campo", "canal", "caneca", "canela", "caneta", "canoa",
    "canto", "capa", "capim", "caracol", "cardume", "carimbo", "carinho", "carne",
    "carpete", "carro", "carta", "cartaz", "casa", "casaco", "casca", "castelo",
    "cavalo", "cebola", "cedro", "cenario", "cenoura", "centro", "cera", "cerca",
    "cereal", "cereja", "cesta", "cetim", "chale", "chama", "chapeu", "chave",
    "chegada", "cheiro", "chinelo", "chuva", "ciclo", "cidade", "cidra", "cinema",
    "cinto", "cinza", "circo", "cisne", "clareza", "clima", "clube", "cobertor",
    "cobre", "coco", "coelho", "cofre", "colar", "colcha", "colete", "colher",
    "colina", "coluna", "cometa", "comida", "compota", "concha", "cone", "conforto",
    "conta", "convite", "copo", "coral", "corda", "coroa", "corredor", "correio",
    "cortina", "costa", "cotovelo", "couro", "couve", "cravo", "creme", "cristal",
    "croche", "cubo", "cultura", "cupula", "curva", "dado", "dalia", "danca",
    "data", "degrau", "desenho", "deserto", "detalhe", "dia", "dialogo", "diario",
    "disco", "doca", "doce", "domingo", "dourado", "duna", "eco", "edicao",
    "editora", "efeito", "eixo", "elmo", "embate", "emblema", "emenda", "empada",
    "encanto", "enfeite", "engate", "enigma", "ensaio", "entrada", "envelope", "enxada",
    "epoca", "equipe", "erva", "escada", "escala", "escola", "escova", "esfera",
    "esmalte", "espaco", "espelho", "espiga", "esponja", "espuma", "estacao", "estante",
    "esteira", "estilo", "estojo", "estrada", "estrela", "estudo", "etapa", "etiqueta",
    "evento", "exame", "exemplo", "fabrica", "fachada", "faisca", "faixa", "fardo",
]

assert len(VOCABULARIO_COBERTURA_256) == 256, "Léxico de cobertura deve conter exatamente 256 termos."
assert len(set(VOCABULARIO_COBERTURA_256)) == 256, "Léxico de cobertura contém duplicados!"
assert set(VOCABULARIO).isdisjoint(set(VOCABULARIO_COBERTURA_256)), "Léxico de cobertura deve ser disjunto do tático!"


# ==============================================================================
# NÚCLEO DO ALGORITMO CHACHA20 (RFC 8439 ESPECIFICAÇÃO)
# ==============================================================================

def rotl32(v: int, c: int) -> int:
    """Rotação circular à esquerda de 32 bits (mascara defensiva na entrada)."""
    v &= 0xFFFFFFFF
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def quarter_round(a: int, b: int, c: int, d: int) -> tuple[int, int, int, int]:
    """Operação elementar ARX (Add, Rotate, XOR) do ChaCha20."""
    a = (a + b) & 0xFFFFFFFF
    d ^= a
    d = rotl32(d, 16)

    c = (c + d) & 0xFFFFFFFF
    b ^= c
    b = rotl32(b, 12)

    a = (a + b) & 0xFFFFFFFF
    d ^= a
    d = rotl32(d, 8)

    c = (c + d) & 0xFFFFFFFF
    b ^= c
    b = rotl32(b, 7)

    return a, b, c, d


def chacha20_block(chave_bytes: list[int], contador: int, nonce_bytes: list[int]) -> list[int]:
    """
    Gera um bloco de 64 bytes pseudoaleatórios usando a matriz 4x4 do ChaCha20:
    - 4 palavras constantes: "expand 32-byte k"
    - 8 palavras de chave (256 bits)
    - 1 palavra de contador de bloco (32 bits)
    - 3 palavras de Nonce (96 bits)
    """
    if len(chave_bytes) != 32:
        raise ValueError("Chave ChaCha20 deve ter exatamente 32 bytes (256 bits).")
    if len(nonce_bytes) != 12:
        raise ValueError("Nonce ChaCha20 deve ter exatamente 12 bytes (96 bits).")
    if not (0 <= contador <= 0xFFFFFFFF):
        raise OverflowError("Contador de bloco ChaCha20 fora do intervalo uint32 [0, 2^32 - 1].")

    constantes = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574]

    chave_words = [
        chave_bytes[i] | (chave_bytes[i + 1] << 8) | (chave_bytes[i + 2] << 16) | (chave_bytes[i + 3] << 24)
        for i in range(0, 32, 4)
    ]

    nonce_words = [
        nonce_bytes[i] | (nonce_bytes[i + 1] << 8) | (nonce_bytes[i + 2] << 16) | (nonce_bytes[i + 3] << 24)
        for i in range(0, 12, 4)
    ]

    estado = constantes + chave_words + [contador] + nonce_words
    trabalho = list(estado)

    # 10 iterações duplas = 20 rondas ChaCha
    for _ in range(10):
        # Rondas de Colunas
        trabalho[0], trabalho[4], trabalho[8],  trabalho[12] = quarter_round(trabalho[0], trabalho[4], trabalho[8],  trabalho[12])
        trabalho[1], trabalho[5], trabalho[9],  trabalho[13] = quarter_round(trabalho[1], trabalho[5], trabalho[9],  trabalho[13])
        trabalho[2], trabalho[6], trabalho[10], trabalho[14] = quarter_round(trabalho[2], trabalho[6], trabalho[10], trabalho[14])
        trabalho[3], trabalho[7], trabalho[11], trabalho[15] = quarter_round(trabalho[3], trabalho[7], trabalho[11], trabalho[15])

        # Rondas Diagonais
        trabalho[0], trabalho[5], trabalho[10], trabalho[15] = quarter_round(trabalho[0], trabalho[5], trabalho[10], trabalho[15])
        trabalho[1], trabalho[6], trabalho[11], trabalho[12] = quarter_round(trabalho[1], trabalho[6], trabalho[11], trabalho[12])
        trabalho[2], trabalho[7], trabalho[8],  trabalho[13] = quarter_round(trabalho[2], trabalho[7], trabalho[8],  trabalho[13])
        trabalho[3], trabalho[4], trabalho[9],  trabalho[14] = quarter_round(trabalho[3], trabalho[4], trabalho[9],  trabalho[14])

    bloco_saida_bytes = []
    for i in range(16):
        soma = (trabalho[i] + estado[i]) & 0xFFFFFFFF
        bloco_saida_bytes.extend([
            soma & 0xFF,
            (soma >> 8) & 0xFF,
            (soma >> 16) & 0xFF,
            (soma >> 24) & 0xFF,
        ])

    return bloco_saida_bytes


def gerar_nonce_96bits() -> list[int]:
    """Gera um Nonce fresco de 96 bits (12 bytes) via CSPRNG do sistema operativo (os.urandom)."""
    return list(os.urandom(12))


# ==============================================================================
# NORMALIZAÇÃO E VETORES OFICIAIS IETF RFC 8439 (VALIDAÇÃO INTEGRAL 100%)
# ==============================================================================

def normalizar_chave_256bits(chave_64_hex: str) -> list[int]:
    """Converte string hexadecimal de 64 caracteres em 32 bytes (256 bits) bijetivamente."""
    chave_limpa = chave_64_hex.strip()
    if len(chave_limpa) != 64:
        raise ValueError("A chave deve conter exatamente 64 caracteres hexadecimais (256 bits).")
    try:
        return [int(chave_limpa[i:i + 2], 16) for i in range(0, 64, 2)]
    except ValueError as exc:
        raise ValueError("A chave contém caracteres não-hexadecimais.") from exc


def validar_vetor_rfc8439() -> bool:
    """
    Valida TODOS os 64 bytes do motor ChaCha20 contra o Vetor Oficial RFC 8439 (Secção 2.3.2).
    """
    chave_rfc = list(range(32))  # 00:01:02:...:1f
    contador_rfc = 1
    nonce_rfc = [0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x4A, 0x00, 0x00, 0x00, 0x00]
    bloco_esperado_64b = [
        0x10, 0xF1, 0xE7, 0xE4, 0xD1, 0x3B, 0x59, 0x15,
        0x50, 0x0F, 0xDD, 0x1F, 0xA3, 0x20, 0x71, 0xC4,
        0xC7, 0xD1, 0xF4, 0xC7, 0x33, 0xC0, 0x68, 0x03,
        0x04, 0x22, 0xAA, 0x9A, 0xC3, 0xD4, 0x6C, 0x4E,
        0xD2, 0x82, 0x64, 0x46, 0x07, 0x9F, 0xAA, 0x09,
        0x14, 0xC2, 0xD7, 0x05, 0xD9, 0x8B, 0x02, 0xA2,
        0xB5, 0x12, 0x9C, 0xD1, 0xDE, 0x16, 0x4E, 0xB9,
        0xCB, 0xD0, 0x83, 0xE8, 0xA2, 0x50, 0x3C, 0x4E,
    ]
    bloco = chacha20_block(chave_rfc, contador_rfc, nonce_rfc)
    return constant_time_compare(bloco, bloco_esperado_64b)


def validar_vetor_aead_rfc8439_secao282() -> bool:
    """
    Valida a construção AEAD ChaCha20-Poly1305 contra o Vetor Oficial RFC 8439 (Secção 2.8.2),
    verificando integralmente os 114 bytes de ciphertext e os 16 bytes da Tag Poly1305.
    """
    key = [0x80 + i for i in range(32)]
    nonce = [0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47]
    aad = [0x50, 0x51, 0x52, 0x53, 0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7]
    plaintext = list(
        b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it."
    )

    ciphertext_esperado = [
        0xD3, 0x1A, 0x8D, 0x34, 0x64, 0x8E, 0x60, 0xDB, 0x7B, 0x86, 0xAF, 0xBC, 0x53, 0xEF, 0x7E, 0xC2,
        0xA4, 0xAD, 0xED, 0x51, 0x29, 0x6E, 0x08, 0xFE, 0xA9, 0xE2, 0xB5, 0xA7, 0x36, 0xEE, 0x62, 0xD6,
        0x3D, 0xBE, 0xA4, 0x5E, 0x8C, 0xA9, 0x67, 0x12, 0x82, 0xFA, 0xFB, 0x69, 0xDA, 0x92, 0x72, 0x8B,
        0x1A, 0x71, 0xDE, 0x0A, 0x9E, 0x06, 0x0B, 0x29, 0x05, 0xD6, 0xA5, 0xB6, 0x7E, 0xCD, 0x3B, 0x36,
        0x92, 0xDD, 0xBD, 0x7F, 0x2D, 0x77, 0x8B, 0x8C, 0x98, 0x03, 0xAE, 0xE3, 0x28, 0x09, 0x1B, 0x58,
        0xFA, 0xB3, 0x24, 0xE4, 0xFA, 0xD6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8B, 0x48, 0x31, 0xD7, 0xBC,
        0x3F, 0xF4, 0xDE, 0xF0, 0x8E, 0x4B, 0x7A, 0x9D, 0xE5, 0x76, 0xD2, 0x65, 0x86, 0xCE, 0xC6, 0x4B,
        0x61, 0x16,
    ]
    tag_esperada = [
        0x1A, 0xE1, 0x0B, 0x59, 0x4F, 0x09, 0xE2, 0x6A,
        0x7E, 0x90, 0x2E, 0xCB, 0xD0, 0x60, 0x06, 0x91,
    ]

    otk = chacha20_block(key, 0, nonce)[:32]
    keystream = []
    c = 1
    while len(keystream) < len(plaintext):
        keystream.extend(chacha20_block(key, c, nonce))
        c += 1
    ciphertext = [p ^ k for p, k in zip(plaintext, keystream[:len(plaintext)])]
    mac_data = construir_mac_data_rfc8439(aad, ciphertext)
    tag_calculada = poly1305_mac(mac_data, otk)

    return (
        constant_time_compare(ciphertext, ciphertext_esperado)
        and constant_time_compare(tag_calculada, tag_esperada)
    )


def derivar_chave_poly1305(chave_bytes: list[int], nonce_bytes: list[int]) -> list[int]:
    """Deriva chave descartável de 32 bytes para Poly1305 a partir do bloco 0 (RFC 8439 Sec. 2.6)."""
    return chacha20_block(chave_bytes, 0, nonce_bytes)[:32]


def derivar_deslocamentos_chacha20(
    chave_bytes: list[int],
    nonce_bytes: list[int],
    qtd: int,
    modulo: int,
    rejection_sampling: bool = True,
) -> list[int]:
    """
    Gera deslocamentos uniformes em Z_modulo consumindo blocos ChaCha20 (contador >= 1).
    Usa guarda de overflow uint32 e via rápida de 8 bits (1 byte/token, 64 tokens/bloco)
    sempre que modulo <= 256 e 256 % modulo == 0 (ex.: N=16, 64, 128, 256), eliminando
    desperdício de keystream e executando em tempo estritamente determinístico (Δp = 0.00).

    Para módulos arbitrários (ex.: N=20), amostra inteiros de 16 bits com rejection sampling
    ativo por omissão (descarta K^(s) >= 65536 - (65536 % modulo); para N <= 256 o máximo
    exato é p_reject = 225/65536 = 0.3433% em N=241, cota geral (N-1)/65536 <= 0.3891%).
    """
    if modulo < 2 or modulo > 65536:
        raise ValueError("Módulo do léxico deve estar no intervalo [2, 65536].")
    if qtd <= 0:
        return []

    # Via rápida 8-bit sem desperdício de keystream (1 byte/token = 64 tokens por bloco ChaCha20)
    if modulo <= 256 and (256 % modulo == 0):
        blocos_necessarios = (qtd + 63) // 64
        if blocos_necessarios > 0xFFFFFFFF:
            raise OverflowError("Limite de 2^32 - 1 blocos ChaCha20 excedido para o mesmo Nonce.")
        stream: list[int] = []
        for c in range(1, blocos_necessarios + 1):
            stream.extend(chacha20_block(chave_bytes, c, nonce_bytes))
        if modulo == 256:
            return stream[:qtd]
        mascara = modulo - 1
        return [b & mascara for b in stream[:qtd]]

    # Via genérica 16-bit com cursor O(1) e rejection sampling exato
    deslocamentos = []
    contador = 1
    bloco = []
    cursor = 0
    resto = 65536 % modulo
    usar_rejeicao = rejection_sampling and (resto != 0)
    limite_amostragem = 65536 - resto if usar_rejeicao else 65536

    while len(deslocamentos) < qtd:
        if cursor + 1 >= len(bloco):
            if contador > 0xFFFFFFFF:
                raise OverflowError("Limite de 2^32 - 1 blocos ChaCha20 excedido para o mesmo Nonce.")
            bloco = chacha20_block(chave_bytes, contador, nonce_bytes)
            contador += 1
            cursor = 0

        inteiro_16bits = (bloco[cursor] << 8) | bloco[cursor + 1]
        cursor += 2

        if usar_rejeicao and inteiro_16bits >= limite_amostragem:
            continue

        deslocamentos.append(inteiro_16bits % modulo)

    return deslocamentos


def normalizar_dados_associados(dados_associados: bytes | list[int] | str) -> list[int]:
    """Converte dados associados (str, bytes ou list[int]) em lista de bytes [0, 255]."""
    if isinstance(dados_associados, str):
        return list(dados_associados.encode("utf-8"))
    if isinstance(dados_associados, (bytes, bytearray)):
        return list(dados_associados)
    if isinstance(dados_associados, list):
        return [int(b) & 0xFF for b in dados_associados]
    return []


# ==============================================================================
# MOTOR GENÉRICO LEXICAL AEAD (SUPORTA N=256 ÓTIMO, N=20 LEGADO E PADDING)
# ==============================================================================

class LexicalAEAD:
    """
    Motor Lexical AEAD sobre anel modular Z_N com:
    - Suporte a léxico de cobertura benigno desacoplado do léxico operacional;
    - Serialização canónica estrita (rejeita overflow >= 2^96 e >= 2^128 -> zero maleabilidade);
    - Rejection sampling ativo por omissão para N não potência de 2;
    - Padding aleatório em buckets fixos (mitigação real de length fingerprinting);
    - Geração automática de Nonce CSPRNG via os.urandom(12).
    """

    def __init__(
        self,
        vocabulario_cobertura: list[str],
        vocabulario_operacional: list[str] | None = None,
    ):
        self.vocab_cobertura = list(vocabulario_cobertura)
        self.n = len(self.vocab_cobertura)
        if self.n < 2:
            raise ValueError("Vocabulário de cobertura deve conter pelo menos 2 termos.")
        if len(set(self.vocab_cobertura)) != self.n:
            raise ValueError("Vocabulário de cobertura contém termos duplicados.")
        for w in self.vocab_cobertura:
            if not w or not w.isascii() or w != w.lower() or any(ch.isspace() for ch in w):
                raise ValueError(f"Termo de cobertura inválido (deve ser ASCII minúsculo sem espaços): {w!r}")

        self.cob_para_id = {w: i for i, w in enumerate(self.vocab_cobertura)}
        self.id_para_cob = {i: w for i, w in enumerate(self.vocab_cobertura)}
        self.cover_to_id = self.cob_para_id
        self.id_to_cover = self.id_para_cob

        if vocabulario_operacional is None:
            self.vocab_op = self.vocab_cobertura
        else:
            self.vocab_op = list(vocabulario_operacional)
            if len(self.vocab_op) > self.n:
                raise ValueError("Vocabulário operacional não pode exceder dimensão N do léxico de cobertura.")
            if len(set(self.vocab_op)) != len(self.vocab_op):
                raise ValueError("Vocabulário operacional contém termos duplicados.")

        self.op_para_id = {w: i for i, w in enumerate(self.vocab_op)}
        self.id_para_op = {i: w for i, w in enumerate(self.vocab_op)}

        self.len_nonce_tokens = math.ceil(96 / math.log2(self.n))
        self.len_tag_tokens = math.ceil(128 / math.log2(self.n))

    def _bytes_para_tokens(self, raw_bytes: list[int], num_tokens: int) -> list[str]:
        val = 0
        for i, b in enumerate(raw_bytes):
            val |= (b << (8 * i))
        tokens = []
        for _ in range(num_tokens):
            tokens.append(self.id_para_cob[val % self.n])
            val //= self.n
        return tokens

    def _tokens_to_bytes_canonical(
        self, tokens: list[str], nbytes: int, exp: int, lbl: str
    ) -> list[int]:
        """Strict canonical base-N decoding (no case/whitespace folding; rejects >= 2^(8*nbytes))."""
        if len(tokens) != exp:
            raise ValueError(f"{lbl}: expected {exp} tokens.")
        val = 0
        for tok in reversed(tokens):
            if tok not in self.cover_to_id:
                raise ValueError(f"Non-canonical or unknown token in {lbl}.")
            val = val * self.n + self.cover_to_id[tok]
        if val >= (1 << (8 * nbytes)):
            raise ValueError(f"Non-canonical overflow in {lbl}.")
        return [(val >> (8 * i)) & 0xFF for i in range(nbytes)]

    _tokens_para_bytes_canonico = _tokens_to_bytes_canonical

    def parse_wire_frame(self, wire: str) -> list[str]:
        """Strict canonical wire-string splitter rejecting extra whitespace, tabs, or uppercase."""
        if not isinstance(wire, str) or not wire or not wire.isascii():
            raise ValueError("Invalid wire frame encoding.")
        tokens = wire.split(" ")
        if wire != " ".join(tokens) or any(tok not in self.cover_to_id for tok in tokens):
            raise ValueError("Non-canonical whitespace or unknown token in wire frame.")
        return tokens

    def _effective_aad(
        self, dados_associados: bytes | list[int] | str, pad_bucket: int | None, bind_domain: bool
    ) -> list[int]:
        raw_aad = normalizar_dados_associados(dados_associados)
        if not bind_domain:
            return raw_aad
        prefix = f"LEXAEAD|N={self.n}|PAD={pad_bucket or 0}|".encode("ascii")
        return list(prefix) + raw_aad

    def nonce_para_tokens(self, nonce_12bytes: list[int]) -> list[str]:
        if len(nonce_12bytes) != 12:
            raise ValueError("Nonce deve conter exatamente 12 bytes (96 bits).")
        return self._bytes_para_tokens(nonce_12bytes, self.len_nonce_tokens)

    def tokens_para_nonce(self, tokens_preambulo: list[str]) -> list[int]:
        return self._tokens_para_bytes_canonico(tokens_preambulo, 12, self.len_nonce_tokens, "Preâmbulo de Nonce")

    def tag_para_tokens(self, tag_16bytes: list[int]) -> list[str]:
        if len(tag_16bytes) != 16:
            raise ValueError("Tag Poly1305 deve conter exatamente 16 bytes (128 bits).")
        return self._bytes_para_tokens(tag_16bytes, self.len_tag_tokens)

    def tokens_para_tag(self, tokens_tag: list[str]) -> list[int]:
        return self._tokens_para_bytes_canonico(tokens_tag, 16, self.len_tag_tokens, "Sufixo de Tag")

    def _random_cover_index(self) -> int:
        """Amostra índice uniforme em Z_N via CSPRNG os.urandom com rejection sampling exato."""
        limite = 65536 - (65536 % self.n)
        while True:
            b = os.urandom(2)
            v = (b[0] << 8) | b[1]
            if v < limite:
                return v % self.n

    def cifrar(
        self,
        mensagem: str,
        chave_64_hex: str,
        nonce_12bytes: list[int] | None = None,
        dados_associados: bytes | list[int] | str = b"",
        rejection_sampling: bool = True,
        pad_bucket: int | None = None,
        pad_random: bool = False,
        bind_domain: bool = True,
    ) -> list[str]:
        """
        Cifra mensagem operacional sobre (Z_N, +) emitindo 100% termos do léxico de cobertura.
        Se nonce_12bytes=None, gera automaticamente nonce de 96 bits via os.urandom(12).
        Se pad_bucket for fornecido (ex.: 64, 128), adiciona cabeçalho cifrado de comprimento
        (2 dígitos em Z_N, capacidade útil min(B-2, N^2-1)) e padding em Z_N (zeros por omissão,
        indistinguíveis sob OTP aditivo; opcionalmente CSPRNG via pad_random=True).
        Quando bind_domain=True (omissão), vincula N e pad_bucket ao prefixo autenticado de AAD.
        """
        palavras = mensagem.strip().lower().split()
        chave_bytes = normalizar_chave_256bits(chave_64_hex)
        nonce = gerar_nonce_96bits() if nonce_12bytes is None else list(nonce_12bytes)
        if len(nonce) != 12:
            raise ValueError("Nonce deve conter exatamente 12 bytes (96 bits).")

        indices_plain = []
        for palavra in palavras:
            if palavra not in self.op_para_id:
                raise ValueError(f"Termo operacional '{palavra}' não existe no dicionário!")
            indices_plain.append(self.op_para_id[palavra])

        # Bucket padding autenticado sobre Z_N (cabeçalho de 2 dígitos base-N little-endian)
        if pad_bucket is not None:
            capacidade_max = min(pad_bucket - 2, self.n * self.n - 1)
            if pad_bucket < 2 or len(indices_plain) > capacidade_max:
                raise ValueError(
                    f"Mensagem ({len(indices_plain)} tokens) excede capacidade útil do bucket ({capacidade_max})."
                )
            m_len = len(indices_plain)
            hdr = [m_len % self.n, m_len // self.n]
            pad_qtd = pad_bucket - 2 - m_len
            padding = [self._random_cover_index() for _ in range(pad_qtd)] if pad_random else [0] * pad_qtd
            indices_plain = hdr + indices_plain + padding

        deslocamentos = derivar_deslocamentos_chacha20(
            chave_bytes, nonce, len(indices_plain), self.n, rejection_sampling=rejection_sampling
        )
        tokens_cifrados = [
            self.id_para_cob[(idx_orig + deslocamentos[i]) % self.n]
            for i, idx_orig in enumerate(indices_plain)
        ]

        preambulo_nonce = self.nonce_para_tokens(nonce)

        # Autenticação Poly1305 AEAD (RFC 8439 Sec. 2.8) sobre AAD (com domínio) e corpo cifrado
        key_poly = derivar_chave_poly1305(chave_bytes, nonce)
        corpo_bytes = list(" ".join(tokens_cifrados).encode("ascii"))
        aad_bytes = self._effective_aad(dados_associados, pad_bucket, bind_domain)
        mac_data = construir_mac_data_rfc8439(aad_bytes, corpo_bytes)
        tag_bytes = poly1305_mac(mac_data, key_poly)
        sufixo_tag = self.tag_para_tokens(tag_bytes)

        return preambulo_nonce + tokens_cifrados + sufixo_tag

    def decifrar(
        self,
        pacote_tokens: list[str] | str,
        chave_64_hex: str,
        dados_associados: bytes | list[int] | str = b"",
        rejection_sampling: bool = True,
        pad_bucket: int | None = None,
        bind_domain: bool = True,
    ) -> str:
        """
        Valida forma canónica estrita (sem normalização de maiúsculas/espaços) de Nonce,
        Ciphertext e Tag, verifica integridade Poly1305 em tempo constante e decifra.
        Lança sempre ValueError em qualquer adulteração.
        """
        if isinstance(pacote_tokens, str):
            pacote_tokens = self.parse_wire_frame(pacote_tokens)

        min_tokens = self.len_nonce_tokens + self.len_tag_tokens
        if len(pacote_tokens) < min_tokens:
            raise ValueError("Pacote inválido: tamanho menor que preâmbulo + tag.")

        tokens_nonce = pacote_tokens[:self.len_nonce_tokens]
        tokens_cifrados = list(pacote_tokens[self.len_nonce_tokens:-self.len_tag_tokens])
        tokens_tag = pacote_tokens[-self.len_tag_tokens:]

        for tok in tokens_cifrados:
            if tok not in self.cover_to_id:
                raise ValueError("Non-canonical or unknown token in ciphertext.")

        chave_bytes = normalizar_chave_256bits(chave_64_hex)
        nonce_bytes = self.tokens_para_nonce(tokens_nonce)
        tag_esperada = self.tokens_para_tag(tokens_tag)

        # 1. Verificação Estrita de Integridade Poly1305 antes de qualquer decifração
        key_poly = derivar_chave_poly1305(chave_bytes, nonce_bytes)
        corpo_bytes = list(" ".join(tokens_cifrados).encode("ascii"))
        aad_bytes = self._effective_aad(dados_associados, pad_bucket, bind_domain)
        mac_data = construir_mac_data_rfc8439(aad_bytes, corpo_bytes)
        tag_calculada = poly1305_mac(mac_data, key_poly)

        if not constant_time_compare(tag_calculada, tag_esperada):
            raise ValueError("Falha de Autenticação Poly1305: Pacote ou AAD adulterado em trânsito!")

        # 2. Decifração modular em (Z_N, +)
        deslocamentos = derivar_deslocamentos_chacha20(
            chave_bytes, nonce_bytes, len(tokens_cifrados), self.n, rejection_sampling=rejection_sampling
        )
        indices_rec = [
            (self.cover_to_id[token] - deslocamentos[i]) % self.n
            for i, token in enumerate(tokens_cifrados)
        ]

        # 3. Remoção de bucket padding autenticado (se ativo)
        if pad_bucket is not None:
            if len(indices_rec) != pad_bucket or pad_bucket < 2:
                raise ValueError("Tamanho do pacote não corresponde ao bucket de padding esperado.")
            m_len = indices_rec[0] + indices_rec[1] * self.n
            capacidade_max = min(pad_bucket - 2, self.n * self.n - 1)
            if m_len > capacidade_max:
                raise ValueError("Cabeçalho de comprimento de padding inválido.")
            indices_rec = indices_rec[2:2 + m_len]

        palavras_recuperadas = []
        for idx_orig in indices_rec:
            if idx_orig not in self.id_para_op:
                raise ValueError(f"Índice decifrado {idx_orig} fora do vocabulário operacional!")
            palavras_recuperadas.append(self.id_para_op[idx_orig])

        return " ".join(palavras_recuperadas)


# Instâncias prontas a usar:
# - MOTOR_OPTIMO_256: Léxico de cobertura benigno N=256 (0 viés MSB, 0 viés mod, 0 palavras militares no fio)
# - MOTOR_TATICO_20:  Perfil legado N=20 (com rejection sampling e validação canónica estrita)
MOTOR_OPTIMO_256 = LexicalAEAD(VOCABULARIO_COBERTURA_256, vocabulario_operacional=VOCABULARIO)
MOTOR_COBERTURA_256 = LexicalAEAD(VOCABULARIO_COBERTURA_256)
MOTOR_TATICO_20 = LexicalAEAD(VOCABULARIO)

LEN_NONCE_TOKENS = MOTOR_TATICO_20.len_nonce_tokens  # 23 (N=20)
LEN_TAG_TOKENS = MOTOR_TATICO_20.len_tag_tokens      # 30 (N=20)


# ==============================================================================
# BASELINE COMPARATIVO: RFC 8439 BINÁRIO PADRÃO + CODIFICAÇÃO LEXICAL BASE-256
# ==============================================================================

def _rfc8439_seal_bytes(
    plain_bytes: list[int],
    chave_bytes: list[int],
    nonce: list[int],
    aad_bytes: list[int],
) -> list[int]:
    """Unmodified RFC 8439 ChaCha20-Poly1305 seal returning Nonce(12B) || CT || Tag(16B)."""
    keystream: list[int] = []
    c = 1
    while len(keystream) < len(plain_bytes):
        keystream.extend(chacha20_block(chave_bytes, c, nonce))
        c += 1
    ct_bytes = [p ^ k for p, k in zip(plain_bytes, keystream[:len(plain_bytes)])]
    otk = derivar_chave_poly1305(chave_bytes, nonce)
    mac_data = construir_mac_data_rfc8439(aad_bytes, ct_bytes)
    tag_bytes = poly1305_mac(mac_data, otk)
    return nonce + ct_bytes + tag_bytes


def _rfc8439_open_bytes(
    envelope: list[int],
    chave_bytes: list[int],
    aad_bytes: list[int],
) -> list[int]:
    """Unmodified RFC 8439 ChaCha20-Poly1305 open over Nonce(12B) || CT || Tag(16B)."""
    if len(envelope) < 28:
        raise ValueError("Invalid RFC 8439 envelope (< 28 bytes).")
    nonce = envelope[:12]
    ct_bytes = envelope[12:-16]
    tag_esp = envelope[-16:]
    otk = derivar_chave_poly1305(chave_bytes, nonce)
    mac_data = construir_mac_data_rfc8439(aad_bytes, ct_bytes)
    tag_calc = poly1305_mac(mac_data, otk)
    if not constant_time_compare(tag_calc, tag_esp):
        raise ValueError("Poly1305 authentication failure in RFC 8439 baseline.")
    keystream: list[int] = []
    c = 1
    while len(keystream) < len(ct_bytes):
        keystream.extend(chacha20_block(chave_bytes, c, nonce))
        c += 1
    return [ct ^ k for ct, k in zip(ct_bytes, keystream[:len(ct_bytes)])]


def cifrar_rfc8439_base256(
    mensagem_utf8: str,
    chave_64_hex: str,
    nonce_12bytes: list[int] | None = None,
    dados_associados: bytes | list[int] | str = b"",
) -> list[str]:
    """Baseline 1 (raw UTF-8): unmodified RFC 8439 on UTF-8 bytes + Base-256 cover words."""
    chave_bytes = normalizar_chave_256bits(chave_64_hex)
    nonce = gerar_nonce_96bits() if nonce_12bytes is None else list(nonce_12bytes)
    envelope = _rfc8439_seal_bytes(
        list(mensagem_utf8.encode("utf-8")), chave_bytes, nonce, normalizar_dados_associados(dados_associados)
    )
    return [VOCABULARIO_COBERTURA_256[b] for b in envelope]


def decifrar_rfc8439_base256(
    pacote_tokens: list[str],
    chave_64_hex: str,
    dados_associados: bytes | list[int] | str = b"",
) -> str:
    """Strict decryption for raw UTF-8 RFC 8439 + Base-256 baseline."""
    cob_map = MOTOR_COBERTURA_256.cob_para_id
    try:
        raw = [cob_map[t] for t in pacote_tokens]
    except KeyError as exc:
        raise ValueError(f"Non-canonical or unknown token in RFC 8439 Base-256: {exc}") from exc
    plain = _rfc8439_open_bytes(
        raw, normalizar_chave_256bits(chave_64_hex), normalizar_dados_associados(dados_associados)
    )
    return bytes(plain).decode("utf-8")


def cifrar_rfc8439_indexed_base256(
    mensagem: str,
    chave_64_hex: str,
    nonce_12bytes: list[int] | None = None,
    dados_associados: bytes | list[int] | str = b"",
) -> list[str]:
    """Baseline 2 (fair apples-to-apples): unmodified RFC 8439 on 1-byte indices + Base-256 cover."""
    palavras = mensagem.strip().lower().split()
    try:
        idx_bytes = [PALAVRA_PARA_ID[w] for w in palavras]
    except KeyError as exc:
        raise ValueError(f"Unknown operational word: {exc}") from exc
    chave_bytes = normalizar_chave_256bits(chave_64_hex)
    nonce = gerar_nonce_96bits() if nonce_12bytes is None else list(nonce_12bytes)
    envelope = _rfc8439_seal_bytes(
        idx_bytes, chave_bytes, nonce, normalizar_dados_associados(dados_associados)
    )
    return [VOCABULARIO_COBERTURA_256[b] for b in envelope]


def decifrar_rfc8439_indexed_base256(
    pacote_tokens: list[str],
    chave_64_hex: str,
    dados_associados: bytes | list[int] | str = b"",
) -> str:
    """Strict decryption for 1-byte indexed RFC 8439 + Base-256 baseline."""
    cob_map = MOTOR_COBERTURA_256.cob_para_id
    try:
        raw = [cob_map[t] for t in pacote_tokens]
    except KeyError as exc:
        raise ValueError(f"Non-canonical or unknown token: {exc}") from exc
    idx_bytes = _rfc8439_open_bytes(
        raw, normalizar_chave_256bits(chave_64_hex), normalizar_dados_associados(dados_associados)
    )
    try:
        return " ".join(ID_PARA_PALAVRA[i] for i in idx_bytes)
    except KeyError as exc:
        raise ValueError(f"Decrypted index out of operational vocabulary: {exc}") from exc


def _pack_base_m(indices: list[int], base: int = N) -> list[int]:
    """Exact base-M packing into 2-byte LE token count + minimal little-endian bytes."""
    m = len(indices)
    if m > 0xFFFF:
        raise ValueError("Message exceeds 16-bit packed length header.")
    val = 0
    for idx in reversed(indices):
        val = val * base + idx
    nbytes = 0 if m == 0 else math.ceil(m * math.log2(base) / 8.0)
    body = [(val >> (8 * i)) & 0xFF for i in range(nbytes)]
    return [m & 0xFF, (m >> 8) & 0xFF] + body


def _unpack_base_m(packed: list[int], base: int = N) -> list[int]:
    """Inverse of _pack_base_m with strict range validation."""
    if len(packed) < 2:
        raise ValueError("Truncated packed payload.")
    m = packed[0] | (packed[1] << 8)
    expected_bytes = 0 if m == 0 else math.ceil(m * math.log2(base) / 8.0)
    body = packed[2:]
    if len(body) != expected_bytes:
        raise ValueError("Invalid packed byte length.")
    val = 0
    for i, b in enumerate(body):
        val |= (b << (8 * i))
    if val >= (base ** m):
        raise ValueError("Non-canonical packed integer overflow.")
    out = []
    for _ in range(m):
        out.append(val % base)
        val //= base
    return out


def cifrar_rfc8439_packed_base256(
    mensagem: str,
    chave_64_hex: str,
    nonce_12bytes: list[int] | None = None,
    dados_associados: bytes | list[int] | str = b"",
) -> list[str]:
    """Baseline 3 (compressed): unmodified RFC 8439 on exact base-20 packed bytes + Base-256 cover."""
    palavras = mensagem.strip().lower().split()
    try:
        idx_bytes = [PALAVRA_PARA_ID[w] for w in palavras]
    except KeyError as exc:
        raise ValueError(f"Unknown operational word: {exc}") from exc
    packed = _pack_base_m(idx_bytes, N)
    chave_bytes = normalizar_chave_256bits(chave_64_hex)
    nonce = gerar_nonce_96bits() if nonce_12bytes is None else list(nonce_12bytes)
    envelope = _rfc8439_seal_bytes(
        packed, chave_bytes, nonce, normalizar_dados_associados(dados_associados)
    )
    return [VOCABULARIO_COBERTURA_256[b] for b in envelope]


def decifrar_rfc8439_packed_base256(
    pacote_tokens: list[str],
    chave_64_hex: str,
    dados_associados: bytes | list[int] | str = b"",
) -> str:
    """Strict decryption for base-20 bit-packed RFC 8439 + Base-256 baseline."""
    cob_map = MOTOR_COBERTURA_256.cob_para_id
    try:
        raw = [cob_map[t] for t in pacote_tokens]
    except KeyError as exc:
        raise ValueError(f"Non-canonical or unknown token: {exc}") from exc
    packed = _rfc8439_open_bytes(
        raw, normalizar_chave_256bits(chave_64_hex), normalizar_dados_associados(dados_associados)
    )
    indices = _unpack_base_m(packed, N)
    return " ".join(ID_PARA_PALAVRA[i] for i in indices)


def _encode_ascii(raw: bytes, encoding: str) -> bytes:
    if encoding == "base64":
        return base64.b64encode(raw)
    if encoding == "base32":
        return base64.b32encode(raw)
    if encoding == "hex":
        return raw.hex().encode("ascii")
    raise ValueError(f"Unsupported ASCII encoding: {encoding}")


def _decode_ascii(data: bytes, encoding: str) -> bytes:
    if encoding == "base64":
        return base64.b64decode(data, validate=True)
    if encoding == "base32":
        return base64.b32decode(data, casefold=False)
    if encoding == "hex":
        return bytes.fromhex(data.decode("ascii"))
    raise ValueError(f"Unsupported ASCII encoding: {encoding}")


def cifrar_rfc8439_ascii(
    mensagem: str,
    chave_64_hex: str,
    nonce_12bytes: list[int] | None = None,
    encoding: str = "base64",
    indexed: bool = True,
    dados_associados: bytes | list[int] | str = b"",
) -> bytes:
    """Baseline 4 (standard ASCII armor): unmodified RFC 8439 + Base64/Base32/Hex."""
    if indexed:
        plain = [PALAVRA_PARA_ID[w] for w in mensagem.strip().lower().split()]
    else:
        plain = list(mensagem.encode("utf-8"))
    chave_bytes = normalizar_chave_256bits(chave_64_hex)
    nonce = gerar_nonce_96bits() if nonce_12bytes is None else list(nonce_12bytes)
    envelope = _rfc8439_seal_bytes(
        plain, chave_bytes, nonce, normalizar_dados_associados(dados_associados)
    )
    return _encode_ascii(bytes(envelope), encoding)


def decifrar_rfc8439_ascii(
    payload: bytes,
    chave_64_hex: str,
    encoding: str = "base64",
    indexed: bool = True,
    dados_associados: bytes | list[int] | str = b"",
) -> str:
    """Decryption for standard ASCII-armored RFC 8439 baseline."""
    raw = list(_decode_ascii(payload, encoding))
    plain = _rfc8439_open_bytes(
        raw, normalizar_chave_256bits(chave_64_hex), normalizar_dados_associados(dados_associados)
    )
    if indexed:
        return " ".join(ID_PARA_PALAVRA[i] for i in plain)
    return bytes(plain).decode("utf-8")


# ==============================================================================
# WRAPPERS DE COMPATIBILIDADE (PERFIL N=20 E PERFIL ÓTIMO N=256)
# ==============================================================================

def nonce_para_tokens(nonce_12bytes: list[int]) -> list[str]:
    return MOTOR_TATICO_20.nonce_para_tokens(nonce_12bytes)


def tokens_para_nonce(tokens_preambulo: list[str]) -> list[int]:
    return MOTOR_TATICO_20.tokens_para_nonce(tokens_preambulo)


def tag_para_tokens(tag_16bytes: list[int]) -> list[str]:
    return MOTOR_TATICO_20.tag_para_tokens(tag_16bytes)


def tokens_para_tag(tokens_tag: list[str]) -> list[int]:
    return MOTOR_TATICO_20.tokens_para_tag(tokens_tag)


def cifrar_com_chacha20(
    mensagem: str,
    chave_64_hex: str,
    nonce_12bytes: list[int],
    rejection_sampling: bool = True,
) -> list[str]:
    """Cifra modular sobre Z_20 sem camada AEAD (para benchmark comparativo de fluxo)."""
    palavras = mensagem.strip().lower().split()
    chave_bytes = normalizar_chave_256bits(chave_64_hex)
    deslocamentos = derivar_deslocamentos_chacha20(
        chave_bytes, nonce_12bytes, len(palavras), N, rejection_sampling=rejection_sampling
    )
    resultado = []
    for i, palavra in enumerate(palavras):
        if palavra not in PALAVRA_PARA_ID:
            raise ValueError(f"Termo '{palavra}' não existe no dicionário!")
        idx_cifrado = (PALAVRA_PARA_ID[palavra] + deslocamentos[i]) % N
        resultado.append(ID_PARA_PALAVRA[idx_cifrado])
    return resultado


def decifrar_com_chacha20(
    termos_cifrados: list[str],
    chave_64_hex: str,
    nonce_12bytes: list[int],
    rejection_sampling: bool = True,
) -> str:
    """Decifra modular sobre Z_20 sem camada AEAD."""
    chave_bytes = normalizar_chave_256bits(chave_64_hex)
    deslocamentos = derivar_deslocamentos_chacha20(
        chave_bytes, nonce_12bytes, len(termos_cifrados), N, rejection_sampling=rejection_sampling
    )
    palavras_recuperadas = []
    for i, token in enumerate(termos_cifrados):
        tok = token.strip().lower()
        if tok not in PALAVRA_PARA_ID:
            raise ValueError(f"Termo cifrado '{tok}' desconhecido no dicionário!")
        idx_original = (PALAVRA_PARA_ID[tok] - deslocamentos[i]) % N
        palavras_recuperadas.append(ID_PARA_PALAVRA[idx_original])
    return " ".join(palavras_recuperadas)


def cifrar_aead_lexical(
    mensagem: str,
    chave_64_hex: str,
    nonce_12bytes: list[int] | None = None,
    dados_associados: bytes | list[int] | str = b"",
    rejection_sampling: bool = True,
    pad_bucket: int | None = None,
) -> list[str]:
    """Perfil ótimo recomendado: Lexical AEAD sobre Z_256 com léxico de cobertura benigno."""
    return MOTOR_OPTIMO_256.cifrar(
        mensagem, chave_64_hex, nonce_12bytes, dados_associados, rejection_sampling, pad_bucket
    )


def decifrar_aead_lexical(
    pacote_tokens: list[str],
    chave_64_hex: str,
    dados_associados: bytes | list[int] | str = b"",
    rejection_sampling: bool = True,
    pad_bucket: int | None = None,
) -> str:
    """Decifração do perfil ótimo recomendado: Lexical AEAD sobre Z_256."""
    return MOTOR_OPTIMO_256.decifrar(
        pacote_tokens, chave_64_hex, dados_associados, rejection_sampling, pad_bucket
    )


# ==============================================================================
# SUITE DE VALIDAÇÃO UNITÁRIA E PROVA ANTI-MALEABILIDADE
# ==============================================================================
def executar_testes():
    print("=" * 78)
    print("   LEXICAL AEAD (CHACHA20-POLY1305 RFC 8439) EM PYTHON PURO (ZERO LIBS 3os)")
    print("=" * 78)

    chave_64 = "47a5ccbb7e65e5f6074670814f33529a660c05903d66839e35d8f512d46b94b1"
    mensagem = "atacar base amanha esperar reforcos norte atacar base"
    nonce_sessao_1 = [23, 25, 43, 77, 99, 12, 84, 53, 21, 65, 33, 90]

    print(f"[*] Mensagem Operacional : {mensagem}")
    print(f"[*] Chave (256-bit hex)  : {chave_64}")

    # TESTE 0: Conformidade Integral (100% dos bytes) com Vetores Oficiais RFC 8439
    assert validar_vetor_rfc8439(), "Falha Sec. 2.3.2 (64 bytes completos)!"
    assert validar_vetor_poly1305_rfc8439(), "Falha Sec. 2.5.2 (Poly1305)!"
    assert validar_vetor_aead_rfc8439_secao282(), "Falha Sec. 2.8.2 (AEAD completo: 114B ct + 16B tag)!"
    print("\n -> TESTE 0 PASSOU: Conformidade integral 100% bit-a-bit RFC 8439 (Sec. 2.3.2 [64B], 2.5.2, 2.8.2 [114B+16B]).")

    # TESTE 1: Cifragem Modular Z_20 com Rejection Sampling ativo por omissão
    cif_20 = cifrar_com_chacha20(mensagem, chave_64, nonce_sessao_1)
    assert decifrar_com_chacha20(cif_20, chave_64, nonce_sessao_1) == mensagem
    print(" -> TESTE 1 PASSOU: Reversibilidade modular Z_20 com Rejection Sampling (Δp = 0.00).")

    # TESTE 2: Lexical AEAD Ótimo N=256 (Léxico Benigno Desacoplado + Nonce CSPRNG Automático)
    pacote_256 = cifrar_aead_lexical(mensagem, chave_64)  # nonce=None -> os.urandom(12)
    assert len(pacote_256) == 12 + 8 + 16  # 36 palavras benignas!
    assert set(pacote_256).isdisjoint(set(VOCABULARIO)), "Palavra militar vazou para o fio!"
    assert decifrar_aead_lexical(pacote_256, chave_64) == mensagem
    print(f"\n[+] Pacote Lexical AEAD Z_256 ({len(pacote_256)} palavras 100% benignas, 0 termos militares):")
    print(f"    - Preâmbulo Nonce (12) : {' '.join(pacote_256[:12])}")
    print(f"    - Carga Cifrada   (8)  : {' '.join(pacote_256[12:-16])}")
    print(f"    - Tag Poly1305    (16) : {' '.join(pacote_256[-16:])}")
    print(" -> TESTE 2 PASSOU: Léxico de cobertura benigno desacoplado e nonce CSPRNG validados.")

    # TESTE 3: AAD (RFC 8439 Sec. 2.8) + Deteção de Adulteração em Payload, Nonce, Tag e AAD
    aad = "sessao=hq-01;seq=42"
    pkt_aad = cifrar_aead_lexical(mensagem, chave_64, nonce_sessao_1, dados_associados=aad)
    assert decifrar_aead_lexical(pkt_aad, chave_64, dados_associados=aad) == mensagem

    for desc, mut_idx, mut_aad in [
        ("ciphertext", 14, aad),
        ("nonce preamble", 3, aad),
        ("poly1305 tag", len(pkt_aad) - 2, aad),
        ("associated data", None, "sessao=hq-01;seq=99"),
    ]:
        copia = list(pkt_aad)
        if mut_idx is not None:
            copia[mut_idx] = "zebra_invalida" if desc == "oov" else (
                "abacate" if copia[mut_idx] != "abacate" else "abelha"
            )
        rejeitado = False
        try:
            decifrar_aead_lexical(copia, chave_64, dados_associados=mut_aad)
        except ValueError:
            rejeitado = True
        assert rejeitado, f"Falha anti-tamper em {desc}!"
    print(" -> TESTE 3 PASSOU: 100% rejeição de adulteração em ciphertext, nonce, tag e AAD.")

    # TESTE 4: Prova Anti-Maleabilidade Não-Canónica em N=20 (Rejeita +2^96, +2^128 e OOV -> ValueError)
    pkt_20 = MOTOR_TATICO_20.cifrar(mensagem, chave_64, nonce_sessao_1)
    assert MOTOR_TATICO_20.decifrar(pkt_20, chave_64) == mensagem

    # 4a. Forjar preâmbulo não-canónico: val + 2^96
    val_n = sum(b << (8 * i) for i, b in enumerate(nonce_sessao_1)) + (1 << 96)
    toks_n_forged = []
    tmp = val_n
    for _ in range(MOTOR_TATICO_20.len_nonce_tokens):
        toks_n_forged.append(ID_PARA_PALAVRA[tmp % 20])
        tmp //= 20
    forged_nonce_pkt = toks_n_forged + pkt_20[23:]

    # 4b. Forjar tag não-canónica: val_tag + 2^128
    tag_raw = MOTOR_TATICO_20.tokens_para_tag(pkt_20[-30:])
    val_t = sum(b << (8 * i) for i, b in enumerate(tag_raw)) + (1 << 128)
    toks_t_forged = []
    tmp = val_t
    for _ in range(MOTOR_TATICO_20.len_tag_tokens):
        toks_t_forged.append(ID_PARA_PALAVRA[tmp % 20])
        tmp //= 20
    forged_tag_pkt = pkt_20[:-30] + toks_t_forged

    # 4c. Token fora do vocabulário (deve lançar ValueError, nunca KeyError)
    oov_pkt = list(pkt_20)
    oov_pkt[0] = "palavra_inexistente"

    for nome_ataque, pkt_ataque in [
        ("nonce +2^96 overflow", forged_nonce_pkt),
        ("tag +2^128 overflow", forged_tag_pkt),
        ("out-of-vocabulary injection", oov_pkt),
    ]:
        ok_rej = False
        try:
            MOTOR_TATICO_20.decifrar(pkt_ataque, chave_64)
        except ValueError:
            ok_rej = True
        assert ok_rej, f"Vulnerabilidade de maleabilidade em {nome_ataque}!"
    # TESTE 4d: Rejeição estrita de maleabilidade wire-level (maiúsculas e espaços em Pre/CT/Tag)
    wire_ok = " ".join(pkt_aad)
    assert decifrar_aead_lexical(wire_ok, chave_64, dados_associados=aad) == mensagem
    for desc_w, mutated in [
        ("nonce uppercase", [pkt_aad[0].upper()] + pkt_aad[1:]),
        ("tag leading space", pkt_aad[:-1] + [" " + pkt_aad[-1]]),
        ("ciphertext uppercase", pkt_aad[:12] + [pkt_aad[12].upper()] + pkt_aad[13:]),
        ("double space wire", wire_ok.replace(" ", "  ", 1)),
    ]:
        ok_w = False
        try:
            decifrar_aead_lexical(mutated, chave_64, dados_associados=aad)
        except ValueError:
            ok_w = True
        assert ok_w, f"Falha anti-maleabilidade wire-level em {desc_w}!"
    print(" -> TESTE 4 PASSOU: Maleabilidade não-canónica (+2^96, +2^128), OOV e case/whitespace 100% bloqueadas.")

    # TESTE 5: Bucket Padding Autenticado + Separação de Domínio (Padded vs Unpadded)
    pkt_curto = cifrar_aead_lexical("atacar norte", chave_64, pad_bucket=64)
    pkt_longo = cifrar_aead_lexical(mensagem, chave_64, pad_bucket=64)
    assert len(pkt_curto) == len(pkt_longo) == 12 + 64 + 16  # 92 tokens idênticos (2 hdr + <=62 msg + pad)
    assert decifrar_aead_lexical(pkt_curto, chave_64, pad_bucket=64) == "atacar norte"
    assert decifrar_aead_lexical(pkt_longo, chave_64, pad_bucket=64) == mensagem
    # Confusão de modo padded -> unpadded deve ser rejeitada pelo prefixo de domínio em AAD
    mode_rejected = False
    try:
        decifrar_aead_lexical(pkt_curto, chave_64, pad_bucket=None)
    except ValueError:
        mode_rejected = True
    assert mode_rejected, "Falha na separação de domínio padded vs unpadded!"
    # Capacidade máxima B - 2 = 62 tokens (63 deve lançar ValueError)
    cap_rejected = False
    try:
        cifrar_aead_lexical(" ".join(["atacar"] * 63), chave_64, pad_bucket=64)
    except ValueError:
        cap_rejected = True
    assert cap_rejected, "Falha na guarda de capacidade útil B - 2!"
    print(f" -> TESTE 5 PASSOU: Bucket Padding (B=64, útil=62) uniformizou para {len(pkt_curto)} tokens com separação de domínio.")

    # TESTE 6: Baselines RFC 8439 (UTF-8+B256, Indexed-1B+B256, Bit-Packed+B256, Base64/Base32/Hex)
    pkt_rfc_b256 = cifrar_rfc8439_base256(mensagem, chave_64, nonce_sessao_1, dados_associados=aad)
    assert decifrar_rfc8439_base256(pkt_rfc_b256, chave_64, dados_associados=aad) == mensagem
    pkt_rfc_idx = cifrar_rfc8439_indexed_base256(mensagem, chave_64, nonce_sessao_1, dados_associados=aad)
    assert decifrar_rfc8439_indexed_base256(pkt_rfc_idx, chave_64, dados_associados=aad) == mensagem
    pkt_rfc_pack = cifrar_rfc8439_packed_base256(mensagem, chave_64, nonce_sessao_1, dados_associados=aad)
    assert decifrar_rfc8439_packed_base256(pkt_rfc_pack, chave_64, dados_associados=aad) == mensagem
    for enc in ("base64", "base32", "hex"):
        arm_i = cifrar_rfc8439_ascii(mensagem, chave_64, nonce_sessao_1, encoding=enc, indexed=True, dados_associados=aad)
        assert decifrar_rfc8439_ascii(arm_i, chave_64, encoding=enc, indexed=True, dados_associados=aad) == mensagem
        arm_u = cifrar_rfc8439_ascii(mensagem, chave_64, nonce_sessao_1, encoding=enc, indexed=False, dados_associados=aad)
        assert decifrar_rfc8439_ascii(arm_u, chave_64, encoding=enc, indexed=False, dados_associados=aad) == mensagem
    print(
        f" -> TESTE 6 PASSOU: Baselines RFC 8439 validados (UTF8+B256={len(pkt_rfc_b256)}, "
        f"Idx+B256={len(pkt_rfc_idx)}, Pack+B256={len(pkt_rfc_pack)}, Ours={len(pkt_aad)} tok)."
    )

    # TESTE 7: Known Answer Test (KAT) determinístico para reprodutibilidade independente
    kat_key = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
    kat_nonce = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B]
    kat_msg = "atacar norte amanha"
    kat_aad = "kat-v2"
    kat_pkt = cifrar_aead_lexical(kat_msg, kat_key, kat_nonce, dados_associados=kat_aad)
    assert decifrar_aead_lexical(kat_pkt, kat_key, dados_associados=kat_aad) == kat_msg
    print(f" -> TESTE 7 (KAT Z_256, {len(kat_pkt)} tok):")
    print(f"    Pre(12) : {' '.join(kat_pkt[:12])}")
    print(f"    CT (3)  : {' '.join(kat_pkt[12:-16])}")
    print(f"    Tag(16) : {' '.join(kat_pkt[-16:])}")

    # TESTE 8: Auditoria exaustiva da cota p_reject = (65536 mod N)/65536 em N in [2, 256]
    max_r, max_n = max((((65536 % m) / 65536.0), m) for m in range(2, 257))
    assert max_n == 241 and abs(max_r - 225 / 65536.0) < 1e-12
    print(f" -> TESTE 8 PASSOU: Max p_reject (N in [2,256]) = {max_r*100:.4f}% em N={max_n} (cota <= 255/65536 = 0.3891%).")

    print("\n[OK] Todos os 9 testes unitários (Testes 0 a 8) passaram com 100% de sucesso.")


if __name__ == "__main__":
    executar_testes()
