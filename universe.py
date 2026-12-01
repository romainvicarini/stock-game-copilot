"""Univers éligible présumé (à confronter à la liste réelle de la plateforme).

Clé = ticker Yahoo. Symbole Boursorama temps réel via bourso_symbol().
"""

LEV_ETF = {
    # ticker: (nom, levier, sous-jacent Yahoo)
    "LVC.PA": ("Amundi CAC 40 Daily 2x Leveraged", 2.0, "^FCHI"),
    "BX4.PA": ("Amundi CAC 40 Daily -2x Inverse", -2.0, "^FCHI"),
    "LQQ.PA": ("Amundi Nasdaq-100 Daily 2x Leveraged", 2.0, "^NDX"),
    "CL2.PA": ("Amundi MSCI USA Daily 2x Leveraged", 2.0, "^GSPC"),
    "LVE.PA": ("Amundi Euro Stoxx 50 Daily 2x Leveraged", 2.0, "^STOXX50E"),
    "BXX.PA": ("Amundi Euro Stoxx 50 Daily -2x Inverse", -2.0, "^STOXX50E"),
    "DSB.PA": ("Euro Stoxx 50 Daily Double Short (à vérifier)", -2.0, "^STOXX50E"),
    "LVD.PA": ("Amundi DAX Daily 2x Leveraged", 2.0, "^GDAXI"),
}

# SBF 120 (approximation 2025-2026) — tickers Yahoo .PA
PARIS = """AC AI AIR CS BNP EN BVI CAP CA ACA BN DSY EDEN ENGI EL ERF RMS KER OR LR MC ML ORA RI PUB RNO SAF SGO SAN SU
GLE STLAP STMPA TEP HO TTE URW VIE DG MT ADP AF ALO AMUN ATO BB BIM BOL COFA COV AM ELIS ERA RF ETL FDJ FGR FNAC FR
GET GFC IPN IPS DEC LI MMB MF NEX NK RCO RXL RUI SCR SESG SK SOI SOP SPIE SW TE TFI TRI UBI VIV VK VLA VRLA VCT WLN
DIM ITP AYV VIRI EXA FRVIA NEOEN PLX MAU CLARI OVH ALTA EMEIS ELIOR DBG BEN IDL LSS""".split()

# Grandes valeurs européennes (si la plateforme les propose)
EUROPE = """ASML.AS INGA.AS ADYEN.AS PRX.AS AD.AS PHIA.AS SAP.DE SIE.DE ALV.DE DTE.DE ADS.DE BAS.DE BAYN.DE BMW.DE MBG.DE
VOW3.DE IFX.DE MUV2.DE DB1.DE RHM.DE ENR.DE ABI.BR ISP.MI UCG.MI ENEL.MI ENI.MI RACE.MI IBE.MC SAN.MC BBVA.MC ITX.MC
NOKIA.HE""".split()

# Actions US (confirmé le 05/10 : la plateforme propose actions françaises, actions US et ETF).
# Liste exacte de la plateforme inconnue -> champ "tickers absents" dans le tableau de bord.
US = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO COST NFLX AMD PEP ADBE CSCO TMUS INTC QCOM TXN AMGN INTU
ISRG CMCSA HON AMAT BKNG VRTX ADP SBUX GILD MU LRCX ADI PANW REGN MDLZ KLAC SNPS CDNS MELI CRWD PYPL MAR
ABNB ORLY CTAS MRVL CEG FTNT DASH WDAY ADSK PCAR ROP CPRT MNST CHTR NXPI TTD PAYX AEP FAST ODFL ROST EA
DDOG KHC VRSK CTSH EXC XEL GEHC BKR CSGP IDXX TEAM ZS ON LULU DXCM BIIB MDB WBD GFS ARM PLTR MSTR APP
AXON SHOP PDD COIN HOOD SMCI IONQ RGTI QBTS OKLO NBIS CRWV SOUN MARA RIOT AFRM UPST RKLB ASTS SOFI RDDT
CVNA DKNG ROKU SNAP PATH CLSK CIFR IREN HUT WULF APLD CORZ BBAI SMR LEU RIVN LCID NIO XPEV GME TSM ORCL
UBER DELL HPE ANET VST TLN JPM GS MS BAC WFC C BA DIS NKE WMT KO MCD JNJ PFE MRK LLY UNH V MA XOM CVX""".split()

INDICES = ["^FCHI", "^STOXX50E", "^GDAXI", "^NDX", "^GSPC", "^VIX"]


def bourso_symbol(t: str):
    if t in INDICES:
        return {"^FCHI": "1rPCAC"}.get(t)
    if t in LEV_ETF:
        return "1rT" + t.split(".")[0]
    if t.endswith(".PA"):
        return "1rP" + t[:-3]
    if t.endswith(".AS"):
        return "1rA" + t[:-3]  # 15 min différé
    return None


def all_tickers(include_europe=True, include_us=True):
    t = [p + ".PA" for p in PARIS] + list(LEV_ETF)
    if include_europe:
        t += EUROPE
    if include_us:
        t += US
    return t


def region(t: str) -> str:
    if t in LEV_ETF:
        return "ETF levier"
    if t.endswith(".PA"):
        return "Paris"
    if "." in t:
        return "Europe"
    return "US"
