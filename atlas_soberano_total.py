"""
SOL PROPRIO MILK v4.0 — RAG TF-IDF + cosine similarity
Substitui v3.0 RandomForest que devolvia sempre "5 Documentos".
pip install scikit-learn numpy python-dotenv
"""
import os, sys, pickle, shutil
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class C:
    DIR = Path.home() / "milk_ai"
    CORPUS = DIR / "corpus"
    MODELS = DIR / "models"
    MODEL = MODELS / "atlas_soberano_total.pkl"
    IMPORT = Path(r"C:\Users\Utilizador\milk_ai\documentos_importar")
    EXT = {".txt", ".md", ".csv", ".json", ".py", ".html", ".xml", ".gs", ".js"}
    CS = 800
    CO = 150
    K = 5

def gerar_corpus():
    d = {
"leitura_territorial.txt": """Leitura territorial Atlas Vivo MILK. CAOP 2024.
Varrimento documental: atas, deliberacoes, orcamento, obras, editais, midia local.
Leitura institucional, simbolica, infraestrutura fisica, desertos culturais.
Sociologia do lazer Dumazedier. Ocio criativo como categoria territorial.
Leitura da infancia, arquitetura como politica social.
Gramatica forte: pressao, componente fisico, limite, primeiro ponto de falha.
3091 freguesias Portugal. 18 distritos + Acores + Madeira. Cobertura 3.2%.""",

"manifesto.txt": """Manifesto MILK. NIPC 518706451. CAE 94991.
Sede: Rua Carlos da Maia 44, 2.Direito, Lisboa 1350-065.
Autores: Eduardo Mauricio Vieira Cabral e Araujo (ORCID 0007-0009-6892-6570),
Nuno A. (ORCID 0009-0009-1781-4020).
Missao: encontro colaborativo para artistas, performers e comunidade.
Visao: referencia inovadora setor cultural portugues e lusofono.
Valores: Encontro, Inovacao, Inclusao, Colaboracao.
Clarice Lispector: quero uma verdade inventada.""",

"ecossistema.txt": """Ecossistema Cultural MILK. Ciclo: investigacao-criacao-discurso-memoria-pertenca-sustentabilidade.
16 seres: 1.Moura Encantada 2.Lobisomem 3.Bruxas 4.Bicho 5.Santa Companhia
6.Mouro 7.Feiticeira 8.Transmontano 9.Zangaroto 10.Maroto 11.Trasgo 12.Diabo
13.Bruxo 14.Fada 15.Gigante 16.Anao.
5 dispositivos: Livro Cubo, Dado Sem Lado, 7 Dinamicas Vivas, Matriz Escultorica, Caderno.
Codeberg milkivc 8 repos: atlas-datasets, atlas-docs, atlas-vivo-milk,
catalogo-operacional-milk, folclore-vivo-metodologia, milk-dispositivos-curatoriais, milkivc, site-institucional.""",

"folclore.txt": """Folclore Vivo MILK — 150 festividades inventariadas.
Norte: Romaria Senhora Agonia Viana, Feiras Novas Ponte Lima, Coca Moncao.
Centro: Tabuleiros Tomar, Remedios Lamego. Lisboa: Santo Antonio 12-13 junho.
Algarve: Carnaval Loule. Madeira: Festa Flor Funchal. Acores: Senhor Santo Cristo.
Moura Encantada: corpo metamorfico, Mead genero construcao, Gluckman liminaridade,
Mauer nao-binariedade. Lobisomem: liminaridade masculina. Bruxas: poder feminino.
Bicho: o indizivel. Matriz Escultorica: corpo compacto, cabeca grande, textura vinilizada.""",

"principios.txt": """10 Principios Atlas Vivo MILK:
1.Nao invencao 2.Autoridade humana 3.Preservacao originais
4.Registo proveniencia 5.Distinguir facto de inferencia
6.Nao regressao 7.Convite nao sentenca 8.Continuidade
9.Cumulatividade 10.Debolucao
Vocabulario: SILENCIO TENSAO VAZIO_ATIVO SATURACAO.""",

"infraestrutura.txt": """Infraestrutura cPanel MILK. Servidor troi.ptservidor.net.
Dominio associacaomilk.pt. 5 fases: 1.Codeberg SWHID 2.CAOP INSPIRE DCAT-AP-PT
3.WebApp Apps Script producao 17 ficheiros 4.Interoperabilidade iAP SNIG DGC AMA
5.Preservacao Zenodo DOI ORCID. Endpoint producao Apps Script ativo.""",

"codigo.txt": """Codigo Consolidado MILK v2.1. DL 139/2009 PCI. Portaria 325/2023.
WCAG 2.2 AA. ISO 24495-1:2023. RGPD. AI Act. NIS2.
5 Umbrais: Convite, Leitura, Diagnostico, Proposta, Devolucao.
SIFIDE. PRIMA 2026. HORIZON-CL2-2026-01-HERITAGE prazo 23/09/2026.
ERASMUS+ KA2/KA210. Interoperabilidade: CAOP, INSPIRE, DCAT-AP-PT, DataCite 4.4,
MatrizPCI, Europeana EDM, FAIR+CARE, OAI-PMH, Dublin Core, ISO 19115/19139.""",

"nucleos.txt": """Nucleos MILK: 1.OCSR Observatorio Culturas Saberes Rituais
(soberania nomeacao, nao substitui fontes oficiais, complementa leitura sensivel)
2.FOLCLORE (150 festividades, Mead Gluckman Mauer)
3.FALArte (10 mecanicas, Cosmic Flow 30 dias)
4.Bussola (4 eixos: património imaterial, analise contemporanea, universos narrativos, mediacao)""",

"norma_mae.txt": """Norma-Mae Canonica. Dissertacao mestrado Eduardo Mauricio = matriz-raiz.
Hermeneutica C1 = transposicao controlada entre fontes e operacionalizacao.
Na duvida: nao inventar, nao presumir, nao completar. Registar e perguntar.
Cadeia: Dissertacao-Matriz-Hermeneutica C1-Corpus-Objecto Canonico-Perfis-
Interoperabilidade-Engenharia-Validacao-Evidencia-Elegibilidade-Destino-Preservacao.""",

"curadorias.txt": """Curadorias MILK. Livro Cubo: 6 faces, dispositivo sensorial.
Festival Dado Sem Lado: 12 dispositivos autopoiéticos. Butler, hooks, Preciado,
Anzaldua, Haraway, Boaventura. Arte como resistencia. LGBTI+.
3 Camadas: Publica (Das Offene Rilke), Invisivel (Barzakh Khayal Ibn Arabi),
Editorial (Abgeschiedenheit Eckhart). Nada publicado sem revisao humana.""",

"existencialismo.txt": """Casa que Nao Existe: arquitetura de reaparição territorial.
Pedra guarda historia. Parede sem casa nao perdeu memoria. Destroco chama alguem.
10 Dinamicas: Pedras que Contam, Paredes que Escutam, Destrocos como Arquivo,
Ruinas que Performam, Planta Casa Impossivel, Carta Casa Inexistente,
Coisas Pequenas, Sabores, Vozes, Cartografia Ausencias.
PERCEPTIO: visao, audicao, tato, olfato, gosto, equilibrio, clareza mental.""",

"dispositivos.txt": """Dispositivos: Galeria Diletante (palavra-imagem-bilhete),
Fucô (fareja vestigios, Cronicas Caotadas), Dado Sem Lado (desvio e acaso),
Diario Viagem (percursos territoriais), Meu Bairro (propostas, jogo Sherloquei),
Arquivo Coisas Pequenas (chave, botao, colher, flor seca, bilhete).
Oficinas: Que Saco, Descarte com Arte, Souvenir Circular.""",

"tecido_cultural.txt": """Tecido cultural vivo Portugal — 300+ instituicoes.
DGArtes 2023-2026 148M euros 230 estruturas. RPAC. RTCP 80 teatros.
MMP E.P.E. 39 museus 2023. Lisboa: MNAA, Gulbenkian+CAM, MAAT, CCB/MAC, MUDE.
Porto: Serralves, Casa Musica. Montemor-o-Novo: Espaco do Tempo.
Acores: Arquipelago Ribeira Grande. Madeira: MUDAS Paulo David.
Descentralizado, nao bipolar. Ecossistema denso per capita Europa Sul.""",

"girias.txt": """Girias e variantes linguisticas Portugal MatrizPCI.
Mafra: saloio (çala/salah oracao islamica Reconquista).
Madeira: apastorar, apilhar, arrejeira, semilha, lapinha.
Acores: carpiada/escaldada (Sta Maria), brendeiro (Faial), merendeira (Sao Jorge).
Minderico Minde: criptoleto latiqueiros. baloes=sapatos, mota=vinho, froina=broa.
Quadrazais Sabugal: giria contrabando. argio=dinheiro, alifantes=olhos, almeiro=leite.
Castro Laboreiro Melgaco: Entroido castrejo, farrangalheira, cerilha=fosforo, codo=gelo.""",

"artes_oficios.txt": """Artes oficios Portugal. Cestaria: vime junco rachadeira fiadeira.
Renda Bilros: Vila do Conde Peniche ~1000 rendeiras 1881.
Tecelagem: Covilha mantas, Arraiolos tapetes UNESCO 2021.
Ceramica: barro preto Bisalhaes Vila Real UNESCO 2016 Urgente. Soenga baixa oxigenacao.
Bordallo Pinheiro Alcobaca. Azulejos azul-cobalto. Viuva Lamego Coimbra.
Ferraria: forja bigorna martelo fole. Museu Mertola Ti Brito.
Fado UNESCO 2011 Alfama Mouraria guitarra 12 cordas Amalia Rodrigues.
Cante Alentejano UNESCO 2014 polifonico a cappella. Toponimia: Alfama al-hamma.""",

"motores.txt": """3 Motores Territoriais: 01 Situacao Territorial (vocacao solo conflitos,
GEO API PT CAOP 2024 INE Censos PDM IHRU), 02 Densidade Relacional (presenca humana redes),
03 Fonte Geografica (cartografia). Pipeline Barzakh: convites-triagem-leitura-
diagnostico-proposta-devolucao. Propostas especulativas ate revisao humana.""",

"interoperabilidade.txt": """Interoperabilidade estatal PT. dados.gov.pt 20.9k conjuntos 44.4k ficheiros.
base.gov.pt contratos. diariodarepublica.pt Lei 68/2021. SNIG DGC AMA iAP.
MatrizPCI DGPC Inventario PCI. Europeana EDM. OAI-PMH. Dublin Core.
UNESCO Convencao 2003: salvaguarda participacao comunitaria consentimento.""",

"financiamento.txt": """Financiamento: SIFIDE Incentivos Fiscais ID. PRIMA 2026 cultura cientifica.
HORIZON-CL2-2026-01-HERITAGE UE 23/09/2026. ERASMUS+ KA2/KA210 3 parceiros 3 paises
ate 200k 80% UE. Credito bonificado: IPSS mutualidades misericordias cooperativas.
Portaria 42/2011. Eixo I investimento. Eixo II modernizacao gestao.""",

"dossie_total.txt": """Dossie Total MILK. Fonte-mae continuidade. Consolidacao autoria genealogia
governanca metodologia. Formalizacao 2025 personalidade juridica NIPC 518706451.
Auditoria Cobertura: 3091 freguesias, 100 com conteudo, 2991 por mapear, 3.2%.
Motor Leitura Territorial Reproduzivel: varre fontes, extrai, normaliza, deduplica.
Campo Ourique precedente formal. Privacy-preserving: etnografia, humanidades digitais.""",

"bio_autores.txt": """Eduardo Mauricio Vieira Cabral e Araujo ORCID 0007-0009-6892-6570:
historiador mestre educacao ator artista visual professor universitario.
2011 CCBEU Sao Bernardo Campo. 2016 Plantando Sonhos Sesc Belenzinho-SP.
2017 Casa da Xiclet Sao Paulo. Consulado Portugal SP. Universidade Plinio Leite Niteroi.
Nuno A. ORCID 0009-0009-1781-4020 co-autor.
Dissertacao mestrado = matriz-raiz genealogica do Atlas Vivo MILK.""",

"hermeneutica.txt": """Hermeneutica C1: transposicao controlada entre fontes e operacionalizacao.
Ingestao entidades documentais: origem, data, tipo, territorio, estado relevancia.
Subcamadas: recolha, classificacao, datacao, triagem, deduplicacao formal/estrutural,
pre-sintese. Capacidade real: construir relacao entre fontes heterogeneas.
Ler documentos, sinais materiais, padroes relacionais, tracos simbolicos, indicios.""",

"diversidade.txt": """Diversidade MILK. Coordenacao Inclusao Acessibilidade: acesso equitativo.
Deficiencia, migrantes, perifericas, LGBTQIAPN+. Dado Sem Lado visibilidade LGBTI+.
Guia Queer Lisboa. Festival OXIL. Cartografias do Afecto (Maes pela Diversidade).
Comunicacao: identidade visual uniforme, boletins bilíngues, diretrizes UNESCO UE.""",

"esquema_dados.txt": """Esquema Google Sheets Atlas Vivo MILK.
FREGUESIAS_BASE, FREGUESIAS_POLIGONOS, GEORREFERENCIAS_CAOP2024.
Camada Invisivel: leituras_territorio, documentos, humanos, propostas_infra, fontes_geo.
Operacional: audit_log, rgpd_consentimentos, testes_nao_regressao.
Pontos reais: AVM-PT-000016 Coimbra, 000017 Braga, 000025 Lagos, 000027 Aveiro,
000077 Mogadouro, 000078 Freixo Espada Cinta, 000079 Portalegre.""",

"regulamento.txt": """Regulamento Interno MILK. Categorias: fundador, efetivo, colaborador, honorario, juvenil.
Direitos: votar, eleger, frequentar, receber informacao. Deveres: estatutos, quotas.
Assembleia Geral supremo. Direcao gestao. Conselho Fiscal fiscalizacao.
Quorum ordinario 1/4. Reforcado 3/4 alteracao estatutaria. Telematico ou hibrido.""",

    }
    C.CORPUS.mkdir(parents=True, exist_ok=True)
    C.MODELS.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] A gerar {len(d)} ficheiros corpus...")
    for n, t in d.items():
        (C.CORPUS / n).write_text(t, encoding="utf-8")
    print(f"[OK] {len(d)} ficheiros em {C.CORPUS}")

def importar_locais():
    pasta = C.IMPORT
    sub = "--subpastas" in sys.argv
    if "--importar" in sys.argv:
        i = sys.argv.index("--importar")
        if i + 1 < len(sys.argv) and not sys.argv[i+1].startswith("--"):
            pasta = Path(sys.argv[i+1])
    if not pasta.exists():
        print(f"[INFO] Pasta importacao nao existe: {pasta}")
        print(f"[INFO] Crie a pasta e coloque ficheiros la, ou use:")
        print(f'[INFO] python atlas_soberano_total.py --importar "C:\\caminho"')
        return 0
    C.CORPUS.mkdir(parents=True, exist_ok=True)
    if sub:
        fs = [f for f in pasta.rglob("*") if f.is_file() and f.suffix.lower() in C.EXT]
    else:
        fs = [f for f in pasta.iterdir() if f.is_file() and f.suffix.lower() in C.EXT]
    if not fs:
        print(f"[AVISO] Nenhum ficheiro em {pasta}. Suportados: {', '.join(sorted(C.EXT))}")
        return 0
    print(f"[INFO] A importar {len(fs)} ficheiros de {pasta}")
    n = 0
    for f in fs:
        dst = C.CORPUS / f.name
        c = 1
        while dst.exists():
            dst = C.CORPUS / f"{f.stem}_{c}{f.suffix}"
            c += 1
        try:
            shutil.copy2(f, dst)
            n += 1
            print(f"  [+] {f.name}")
        except Exception as e:
            print(f"  [ERRO] {f.name}: {e}")
    print(f"[OK] {n} ficheiros importados")
    return n

def chunk_text(text, size=C.CS, overlap=C.CO):
    chunks, start = [], 0
    while start < len(text):
        c = text[start:start+size].strip()
        if c: chunks.append(c)
        start += size - overlap
    return chunks

class RAGMILK:
    def __init__(self):
        self.chunks, self.meta = [], []
        self.vec = TfidfVectorizer(lowercase=True, max_features=5000, ngram_range=(1, 2))
        self.matrix = None

    def treinar(self):
        if not C.CORPUS.exists() or not list(C.CORPUS.glob("*.txt")):
            gerar_corpus()
        print("A carregar corpus...")
        fs = []
        for e in C.EXT:
            fs.extend(C.CORPUS.glob(f"*{e}"))
        for f in sorted(set(fs)):
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except:
                t = f.read_text(encoding="latin-1", errors="replace")
            for i, c in enumerate(chunk_text(t)):
                self.chunks.append(c)
                self.meta.append({"f": f.name, "i": i})
        print(f"[OK] {len(self.chunks)} chunks")
        if not self.chunks:
            gerar_corpus()
            return self.treinar()
        self.matrix = self.vec.fit_transform(self.chunks)
        print(f"[OK] TF-IDF: {self.matrix.shape}")

    def consultar(self, q, k=C.K):
        if self.matrix is None: return ["Modelo nao treinado."]
        v = self.vec.transform([q])
        s = cosine_similarity(v, self.matrix).flatten()
        idx = np.argsort(s)[::-1][:k]
        r = []
        for i in idx:
            if s[i] > 0:
                r.append(f"[{self.meta[i]['f']}] {self.chunks[i][:300]}")
        return r if r else ["Sem resultados."]

    def guardar(self):
        with open(C.MODEL, "wb") as f:
            pickle.dump({"c": self.chunks, "m": self.meta, "v": self.vec, "t": self.matrix}, f)
        print(f"IA TREINADA: {C.MODEL}")

def main():
    print("=" * 60)
    print("  SOL PROPRIO MILK v4.0 — RAG (TF-IDF + cosine)")
    print("=" * 60)
    load_dotenv(C.DIR / ".env") if (C.DIR / ".env").exists() else print("Sem .env. Continuando...")
    if "--limpar" in sys.argv and C.CORPUS.exists():
        shutil.rmtree(C.CORPUS)
        print("[INFO] Corpus antigo apagado.")
    if "--importar" in sys.argv:
        importar_locais()
    print("Treinando...")
    ia = RAGMILK()
    ia.treinar()
    ia.guardar()
    print()
    for q in ["Quais sao os 10 principios?", "Quem sao os autores?", "Quais sao os 16 seres?",
              "O que e a Norma-Mae?", "Quais sao os nucleos?", "O que e a Casa que Nao Existe?",
              "Quais sao as girias?", "Que artes e oficios existem?", "Quantas freguesias?",
              "Quais sao os 3 motores?", "O que e o OCSR?", "Como funciona a interoperabilidade?",
              "Que financiamentos existem?", "O que e o Dado Sem Lado?", "5 fases do cPanel?"]:
        r = ia.consultar(q)
        print(f"P: {q}")
        for x in r[:3]: print(f"  -> {x[:200]}")
        print()
    print("TUDO PRONTO!")
    print("=" * 60)
    print("  MODO INTERATIVO (sair: 'sair')")
    print("=" * 60)
    while True:
        try: q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt): break
        if q.lower() in ("sair", "exit", "quit", "q"): break
        if not q: continue
        r = ia.consultar(q, 5)
        print(f"\nTop {len(r)} resultados:")
        for i, x in enumerate(r, 1): print(f"  {i}. {x[:300]}")

if __name__ == "__main__":
    main()
