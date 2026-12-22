/*
==============================================================================
  beta_mc_aplicacao.ox

  Simulação de Monte Carlo baseada na aplicação empírica
  Modelo de Regressão Beta com Dispersão Variável (M2)
  Dados: Fator de Simultaneidade (Zerbinatti, 2008)

  Estrutura do programa:
    PARTE 1 — Aplicação real: ajuste M2, testes LR/W/SR + bootstrap
    PARTE 2 — Monte Carlo baseado na aplicação (tamanho empírico)
              n fixo = 42, parametros = theta_hat, B réplicas bootstrap
    PARTE 3 — Poder empírico para beta2 in {0, -0.20, -0.50, -0.79}
    PARTE 4 — Efeito do tamanho da amostra: n in {42, 84, 126, 210}

  Funções de ligação:
    mu:  logit     phi: log

  Referência: Cribari-Neto & Queiroz (2014), JSCS, 84(1), 186-203.
  Autores: Romulo Barros de Freitas & Daniel Castelo Branco López
           Departamento de Estatística — UFPE
==============================================================================
*/

#include <oxstd.oxh>
#include <oxprob.oxh>
#import  <maximize>
#include <oxstd.oxh>
#include <oxprob.oxh>
#include <maximize.oxh>


/* ── configuração global ─────────────────────────────────────────────────── */
static decl s_link1 = "logit";
static decl s_link2 = "log";

/* ── protótipos ─────────────────────────────────────────────────────────── */
link1(const m);           link2(const m);
link1inv(const m);        link2inv(const m);
link1deriv1(const m);
link1invderiv1(const m);  link2invderiv1(const m);
fLogLik(const vP, const adF, const avS, const amH,
        const mY, const mX, const mZ);
fFisher(const amF, const vP, const mX, const mZ);
fStartingValues(const vc, const Y, const X, const Z);
DropColumn(const mData, const iCol);
FitUnrestricted(const avTh, const adLL, const mY, const mX, const mZ,
                const vS);
FitRestricted(const avTh, const adLL, const mY, const mX, const mZ,
              const iColX, const iColZ, const vS);
StatLR(const ll_i, const ll_r);
StatWald(const vTh, const mX, const mZ, const iPosGlobal);
StatScore(const vTh, const mY, const mX, const mZ, const iPosGlobal);
PosGlobal(const mX, const iColX, const iColZ);
BootPValue(const tau, const vBoot);
RunBootstrap(const amLR, const amW, const amSR,
             const vTh_hat, const vTh_tilde,
             const mY, const mX, const mZ,
             const iColX, const iColZ, const iB);
OneReplicaMC(const vTh_true, const mX, const mZ,
             const iColX, const iColZ, const iB,
             const crit90, const crit95, const crit99,
             const avRej);
WriteHeader(const fh, const sTitle);

/* ============================================================
   MAIN
   ============================================================ */
main()
{
    decl exectime = timer();
    ranseed(1914);          /* semente reprodutível */

    /* ── configuração da simulação ── */
    decl iR  = 1000;            /* réplicas Monte Carlo           */
    decl iB  = 1000;            /* réplicas bootstrap por réplica */
    decl vAlpha = {0.10, 0.05, 0.01};
    decl vCritChi = {quanchi(0.90,1), quanchi(0.95,1), quanchi(0.99,1)};

    /* ── carregar dados reais ── */
    decl data = loadmat("dados_aplicacao.mat");
    decl in42   = rows(data);
    decl logx  = log(data[][0]); // Coluna 0: Potência
    decl mY42  = data[][1];      // Coluna 1: Fator de Simultaneidade
    decl mX42  = ones(in42, 1) ~ logx;
    decl mZ42  = ones(in42, 1) ~ logx;

    /* ============================================================
       PARTE 1: APLICAÇÃO REAL
       ============================================================ */
    print("\n[PARTE 1] Ajustando modelo aos dados reais...\n");

    decl vStart42;
    fStartingValues(&vStart42, mY42, mX42, mZ42);

    decl vTh_hat, dLL_irr;
    FitUnrestricted(&vTh_hat, &dLL_irr, mY42, mX42, mZ42, vStart42);

    /* erros-padrão e p-valores Wald assintóticos */
    decl mFish;
    fFisher(&mFish, vTh_hat, mX42, mZ42);
    decl mFishInv = invert(mFish);
    decl vSE      = sqrt(diagonal(mFishInv))';
    decl vZ       = vTh_hat ./ vSE;
    decl vPZ      = 2.0*(1.0 - probn(fabs(vZ)));

    /* modelo restrito H0: beta2 = 0  (iColX=2, iColZ=0) */
    decl vTh_b2, dLL_b2;
    FitRestricted(&vTh_b2, &dLL_b2, mY42, mX42, mZ42, 2, 0, vStart42);
    decl iPos_b2  = PosGlobal(mX42, 2, 0);
    decl dLR_b2   = StatLR(dLL_irr, dLL_b2);
    decl dW_b2    = StatWald(vTh_hat, mX42, mZ42, iPos_b2);
    decl dSR_b2   = StatScore(vTh_b2, mY42, mX42, mZ42, iPos_b2);
    decl vLR_b2, vW_b2, vSR_b2;
    RunBootstrap(&vLR_b2,&vW_b2,&vSR_b2,
                 vTh_hat,vTh_b2,mY42,mX42,mZ42,2,0,iB);
    decl pLR_b2_a = 1.0-probchi(dLR_b2,1);
    decl pW_b2_a  = 1.0-probchi(dW_b2,1);
    decl pSR_b2_a = 1.0-probchi(dSR_b2,1);
    decl pLR_b2_b = BootPValue(dLR_b2, deleter(vLR_b2,isdotnan(vLR_b2)));
    decl pW_b2_b  = BootPValue(dW_b2,  deleter(vW_b2, isdotnan(vW_b2)));
    decl pSR_b2_b = BootPValue(dSR_b2, deleter(vSR_b2,isdotnan(vSR_b2)));

    /* modelo restrito H0: gamma2 = 0  (iColX=0, iColZ=2) */
    decl vTh_g2, dLL_g2;
    FitRestricted(&vTh_g2, &dLL_g2, mY42, mX42, mZ42, 0, 2, vStart42);
    decl iPos_g2  = PosGlobal(mX42, 0, 2);
    decl dLR_g2   = StatLR(dLL_irr, dLL_g2);
    decl dW_g2    = StatWald(vTh_hat, mX42, mZ42, iPos_g2);
    decl dSR_g2   = StatScore(vTh_g2, mY42, mX42, mZ42, iPos_g2);
    decl vLR_g2, vW_g2, vSR_g2;
    RunBootstrap(&vLR_g2,&vW_g2,&vSR_g2,
                 vTh_hat,vTh_g2,mY42,mX42,mZ42,0,2,iB);
    decl pLR_g2_a = 1.0-probchi(dLR_g2,1);
    decl pW_g2_a  = 1.0-probchi(dW_g2,1);
    decl pSR_g2_a = 1.0-probchi(dSR_g2,1);
    decl pLR_g2_b = BootPValue(dLR_g2, deleter(vLR_g2,isdotnan(vLR_g2)));
    decl pW_g2_b  = BootPValue(dW_g2,  deleter(vW_g2, isdotnan(vW_g2)));
    decl pSR_g2_b = BootPValue(dSR_g2, deleter(vSR_g2,isdotnan(vSR_g2)));

    /* ── Salva PARTE 1 ── */
    decl fA = fopen("resultados_aplicacao.txt","w");
    WriteHeader(fA, "PARTE 1 — APLICACAO REAL (n = 42)");
    fprintln(fA, "Modelo: logit(mu) = b1 + b2*log(x)   |   log(phi) = g1 + g2*log(x)");
    fprintln(fA, "Dados : Fator de Simultaneidade (Zerbinatti, 2008)");
    fprintln(fA, "B     : ", iB, " replicas bootstrap");
    fprintln(fA, "");
    fprintln(fA, "--- Estimativas do modelo irrestrito ---");
    fprintln(fA, "%-12s %12s %12s %10s %10s",
             "Parametro","Estimativa","EP","z stat","p-valor");
    fprintln(fA, "------------------------------------------------------------");
    decl sNomes = {"beta1","beta2","gamma1","gamma2"};
    decl j;
    for (j = 0; j < 4; ++j)
        fprintln(fA, "%-12s %12.5f %12.5f %10.4f %10.4f",
                 sNomes[j], vTh_hat[j], vSE[j], vZ[j], vPZ[j]);
    fprintln(fA, "");
    fprintln(fA, "Log-verossimilhanca irrestrita: %12.4f", dLL_irr);
    fprintln(fA, "AIC: %12.4f", -2*dLL_irr + 8);
    fprintln(fA, "BIC: %12.4f", -2*dLL_irr + 4*log(42));
    fprintln(fA, "");
    fprintln(fA, "--- Testes para H0: beta2 = 0 ---");
    fprintln(fA, "%-8s %12s %12s %12s", "Teste","Estatistica","p-asint","p-boot");
    fprintln(fA, "------------------------------------------------");
    fprintln(fA, "%-8s %12.4f %12.4f %12.4f", "LR",   dLR_b2, pLR_b2_a, pLR_b2_b);
    fprintln(fA, "%-8s %12.4f %12.4f %12.4f", "Wald", dW_b2,  pW_b2_a,  pW_b2_b);
    fprintln(fA, "%-8s %12.4f %12.4f %12.4f", "Score",dSR_b2, pSR_b2_a, pSR_b2_b);
    fprintln(fA, "");
    fprintln(fA, "--- Testes para H0: gamma2 = 0 ---");
    fprintln(fA, "%-8s %12s %12s %12s", "Teste","Estatistica","p-asint","p-boot");
    fprintln(fA, "------------------------------------------------");
    fprintln(fA, "%-8s %12.4f %12.4f %12.4f", "LR",   dLR_g2, pLR_g2_a, pLR_g2_b);
    fprintln(fA, "%-8s %12.4f %12.4f %12.4f", "Wald", dW_g2,  pW_g2_a,  pW_g2_b);
    fprintln(fA, "%-8s %12.4f %12.4f %12.4f", "Score",dSR_g2, pSR_g2_a, pSR_g2_b);
    fclose(fA);
    print("  -> resultados_aplicacao.txt salvo.\n");

    /* ============================================================
       PARTE 2: MONTE CARLO — TAMANHO EMPÍRICO (n = 42, H0 verdadeira)
       ============================================================ */
    print("\n[PARTE 2] Monte Carlo — tamanho empirico (n=42, R=",iR,")...\n");

    decl vTh0_b2 = vTh_hat;
    vTh0_b2[iPos_b2] = 0.0;        

    decl vTh0_g2 = vTh_hat;
    vTh0_g2[iPos_g2] = 0.0;        

    decl mRej_b2 = zeros(6,3);
    decl mRej_g2 = zeros(6,3);
    decl nVal_b2 = 0, nVal_g2 = 0;

    decl r;
    for (r = 0; r < iR; ++r) {
        if (imod(r+1, 100) == 0)
            print("  replica ", r+1, "/", iR, "\n");

        decl vRej_b2;
        OneReplicaMC(vTh0_b2, mX42, mZ42, 2, 0, iB,
                     vCritChi[0], vCritChi[1], vCritChi[2], &vRej_b2);
        if (rows(vRej_b2) > 0) {
            mRej_b2 += vRej_b2;
            ++nVal_b2;
        }

        decl vRej_g2;
        OneReplicaMC(vTh0_g2, mX42, mZ42, 0, 2, iB,
                     vCritChi[0], vCritChi[1], vCritChi[2], &vRej_g2);
        if (rows(vRej_g2) > 0) {
            mRej_g2 += vRej_g2;
            ++nVal_g2;
        }
    }

    decl mTax_b2 = 100.0 * mRej_b2 / max(1, nVal_b2);
    decl mTax_g2 = 100.0 * mRej_g2 / max(1, nVal_g2);

    decl fT = fopen("resultados_tamanho.txt","w");
    WriteHeader(fT, "PARTE 2 — TAMANHO EMPIRICO (n=42)");
    fprintln(fT, "R = ", iR, "  |  B = ", iB,
             "  |  Replicas validas H0:beta2=", nVal_b2,
             "  H0:gamma2=", nVal_g2);
    fprintln(fT, "");
    decl sTestes = {"LR","Wald","Score","LR*","W*","SR*"};
    fprintln(fT, "--- H0: beta2 = 0 ---");
    fprintln(fT, "%-8s %10s %10s %10s", "Teste","alpha=10%","alpha=5%","alpha=1%");
    fprintln(fT, "--------------------------------------");
    for (j = 0; j < 6; ++j)
        fprintln(fT, "%-8s %10.1f %10.1f %10.1f",
                 sTestes[j], mTax_b2[j][0], mTax_b2[j][1], mTax_b2[j][2]);
    fprintln(fT, "");
    fprintln(fT, "--- H0: gamma2 = 0 ---");
    fprintln(fT, "%-8s %10s %10s %10s", "Teste","alpha=10%","alpha=5%","alpha=1%");
    fprintln(fT, "--------------------------------------");
    for (j = 0; j < 6; ++j)
        fprintln(fT, "%-8s %10.1f %10.1f %10.1f",
                 sTestes[j], mTax_g2[j][0], mTax_g2[j][1], mTax_g2[j][2]);
    fprintln(fT, "");
    fprintln(fT, "Nivel nominal de referencia: 10.0 / 5.0 / 1.0");
    fclose(fT);
    print("  -> resultados_tamanho.txt salvo.\n");

    /* ============================================================
       PARTE 3: PODER EMPÍRICO — variando beta2
       ============================================================ */
    print("\n[PARTE 3] Poder empirico — variando beta2...\n");

    decl vBeta2_cen = {0.0, -0.20, -0.50, -0.79};
    decl nCen = rows(vBeta2_cen);
    decl mPoder = zeros(nCen, 18);  

    decl c;
    for (c = 0; c < nCen; ++c) {
        print("  Cenario beta2 = ", vBeta2_cen[c], "\n");
        decl vTh_cen = vTh_hat;
        vTh_cen[iPos_b2] = vBeta2_cen[c];

        decl mRej_cen = zeros(6,3);
        decl nVal_cen = 0;
        for (r = 0; r < iR; ++r) {
            decl vRej_cen;
            OneReplicaMC(vTh_cen, mX42, mZ42, 2, 0, iB,
                         vCritChi[0], vCritChi[1], vCritChi[2], &vRej_cen);
            if (rows(vRej_cen) > 0) {
                mRej_cen += vRej_cen;
                ++nVal_cen;
            }
        }
        decl mTax_cen = 100.0 * mRej_cen / max(1, nVal_cen);
        for (j = 0; j < 6; ++j)
            mPoder[c][j*3 : j*3+2] = mTax_cen[j][];
    }

    decl fP = fopen("resultados_poder.txt","w");
    WriteHeader(fP, "PARTE 3 — PODER EMPIRICO (H0: beta2 = 0, n=42)");
    fprintln(fP, "R = ", iR, "  |  B = ", iB);
    fprintln(fP, "Cenarios de beta2: 0 (H0 verdadeira), -0.20, -0.50, -0.79 (valor estimado)");
    fprintln(fP, "");

    decl a;
    for (a = 0; a < 3; ++a) {
        decl sAlpha = (a==0) ? "alpha=10%" : ((a==1) ? "alpha=5%" : "alpha=1%");
        fprintln(fP, "--- ", sAlpha, " ---");
        fprintln(fP, "%-8s %10s %10s %10s %10s",
                 "Teste","beta2=0","beta2=-0.20","beta2=-0.50","beta2=-0.79");
        fprintln(fP, "---------------------------------------------------");
        for (j = 0; j < 6; ++j) {
            fprintln(fP, "%-8s %10.1f %10.1f %10.1f %10.1f",
                     sTestes[j],
                     mPoder[0][j*3+a],
                     mPoder[1][j*3+a],
                     mPoder[2][j*3+a],
                     mPoder[3][j*3+a]);
        }
        fprintln(fP, "");
    }
    fclose(fP);
    print("  -> resultados_poder.txt salvo.\n");

    /* ============================================================
       PARTE 4: EFEITO DO TAMANHO DA AMOSTRA
       ============================================================ */
    print("\n[PARTE 4] Efeito do tamanho da amostra...\n");

    decl vNs   = {42, 84, 126, 210};
    decl vMult = {1,  2,  3,   5};
    decl nN    = rows(vNs);
    decl mTaxN = zeros(nN, 18);   

    decl ni;
    for (ni = 0; ni < nN; ++ni) {
        decl nn   = vNs[ni];
        decl mult = vMult[ni];
        print("  n = ", nn, "\n");

        /* Uso correto do Kronecker do Ox (**) */
        decl mXn = ones(nn,1) ~ (ones(mult,1) ** logx);
        decl mZn = mXn;

        decl vTh0n = vTh_hat;
        vTh0n[iPos_b2] = 0.0;

        decl mRej_n = zeros(6,3);
        decl nVal_n = 0;
        for (r = 0; r < iR; ++r) {
            decl vRej_n;
            OneReplicaMC(vTh0n, mXn, mZn, 2, 0, iB,
                         vCritChi[0], vCritChi[1], vCritChi[2], &vRej_n);
            if (rows(vRej_n) > 0) {
                mRej_n += vRej_n;
                ++nVal_n;
            }
        }
        decl mTax_n = 100.0 * mRej_n / max(1, nVal_n);
        for (j = 0; j < 6; ++j)
            mTaxN[ni][j*3 : j*3+2] = mTax_n[j][];
    }

    decl fN = fopen("resultados_amostra.txt","w");
    WriteHeader(fN, "PARTE 4 — EFEITO DO TAMANHO DA AMOSTRA (H0: beta2=0)");
    fprintln(fN, "R = ", iR, "  |  B = ", iB);
    fprintln(fN, "n obtido replicando as 42 covariáveis observadas");
    fprintln(fN, "");

    for (a = 0; a < 3; ++a) {
        decl sAlpha = (a==0) ? "alpha=10%" : ((a==1) ? "alpha=5%" : "alpha=1%");
        fprintln(fN, "--- ", sAlpha, " ---");
        fprintln(fN, "%-8s %10s %10s %10s %10s",
                 "Teste","n=42","n=84","n=126","n=210");
        fprintln(fN, "-------------------------------------------");
        for (j = 0; j < 6; ++j) {
            fprintln(fN, "%-8s %10.1f %10.1f %10.1f %10.1f",
                     sTestes[j],
                     mTaxN[0][j*3+a],
                     mTaxN[1][j*3+a],
                     mTaxN[2][j*3+a],
                     mTaxN[3][j*3+a]);
        }
        fprintln(fN, "");
    }
    fclose(fN);
    print("  -> resultados_amostra.txt salvo.\n");

    print("\n====================================================\n");
    print("Tempo total: ", timespan(exectime), "\n");
    print("====================================================\n");
}

/* ============================================================
   FitUnrestricted — ajusta modelo irrestrito via BFGS
   ============================================================ */
FitUnrestricted(const avTh, const adLL, const mY, const mX, const mZ, const vS)
{
    decl vp = vS; 
    decl dF;
    decl fn = [=](const vP,const aF,const aS,const aH){
        return fLogLik(vP,aF,aS,aH,mY,mX,mZ);
    };
    
    // Silencia o otimizador localmente para evitar travamento da pilha global
    MaxControlEps(1e-4, 1e-4);
    MaxControl(-1, 0, 1);
    
    decl ir = MaxBFGS(fn,&vp,&dF,0,FALSE);
    avTh[0] = vp;
    adLL[0] = dF;
    return ir;
}

/* ============================================================
   DropColumn — Remove uma coluna específica (índice 0-based)
   ============================================================ */
DropColumn(const mData, const iCol)
{
    decl c = columns(mData);
    if (iCol == 0) return mData[][1 : c-1];
    if (iCol == c - 1) return mData[][0 : c-2];
    return mData[][0 : iCol-1] ~ mData[][iCol+1 : c-1];
}

/* ============================================================
   FitRestricted — ajusta modelo restrito usando DropColumn
   ============================================================ */
FitRestricted(const avTh, const adLL, const mY, const mX, const mZ,
              const iColX, const iColZ, const vS)
{
    decl p = columns(mX), q = columns(mZ), k = p+q;
    decl mXr, mZr, iPos;
    if (iColX > 0) {
        mXr  = DropColumn(mX, iColX - 1);
        mZr  = mZ;
        iPos = iColX - 1;
    } else {
        mXr  = mX;
        mZr  = DropColumn(mZ, iColZ - 1);
        iPos = p + iColZ - 1;
    }
    decl vp = vS[0:k-2]; 
    decl dF;
    decl fn = [=](const vP,const aF,const aS,const aH){
        return fLogLik(vP,aF,aS,aH,mY,mXr,mZr);
    };
    
    // Silencia o otimizador localmente para evitar travamento da pilha global
    MaxControlEps(1e-4, 1e-4);
    MaxControl(-1, 0, 1);
    
    decl ir = MaxBFGS(fn,&vp,&dF,0,FALSE);

    /* reconstrói theta completo */
    decl vFull = zeros(k,1);
    decl j, idx=0;
    for (j=0; j<k; ++j) {
        if (j==iPos) vFull[j]=0.0;
        else { vFull[j]=vp[idx]; ++idx; }
    }
    avTh[0] = vFull;
    adLL[0] = dF;
    return ir;
}

/* ============================================================
   PosGlobal — índice 0-based do parâmetro testado em theta
   ============================================================ */
PosGlobal(const mX, const iColX, const iColZ)
{
    return (iColX > 0) ? iColX-1 : columns(mX)+iColZ-1;
}

/* ============================================================
   StatLR, StatWald, StatScore
   ============================================================ */
StatLR(const ll_i, const ll_r)
{
    return max(2.0*(ll_i - ll_r), 0.0);
}

StatWald(const vTh, const mX, const mZ, const iPosGlobal)
{
    decl mF; fFisher(&mF, vTh, mX, mZ);
    decl mFI = invert(mF);
    decl v = mFI[iPosGlobal][iPosGlobal];
    if (v <= 0 || isdotnan(v)) return .NaN;
    return (vTh[iPosGlobal]^2.0) / v;
}

StatScore(const vTh, const mY, const mX, const mZ, const iPosGlobal)
{
    decl dD; decl vS;
    fLogLik(vTh,&dD,&vS,0,mY,mX,mZ);
    decl mF; fFisher(&mF, vTh, mX, mZ);
    decl mFI = invert(mF);
    decl v = mFI[iPosGlobal][iPosGlobal];
    if (v <= 0 || isdotnan(v)) return .NaN;
    return (vS[iPosGlobal]^2.0) * v;
}

/* ============================================================
   BootPValue — p-valor empírico com adjustment +1/+1
   ============================================================ */
BootPValue(const tau, const vBoot)
{
    decl n = rows(vBoot);
    if (n == 0) return .NaN;
    return (1.0 + sumc(vBoot .>= tau)) / (n + 1.0);
}

/* ============================================================
   RunBootstrap — iB réplicas bootstrap sob H0
   ============================================================ */
RunBootstrap(const amLR, const amW, const amSR,
             const vTh_hat, const vTh_tilde,
             const mY, const mX, const mZ,
             const iColX, const iColZ, const iB)
{
    decl p=columns(mX), q=columns(mZ);
    decl iPos = PosGlobal(mX,iColX,iColZ);
    decl eta1 = mX*vTh_tilde[0:p-1];
    decl eta2 = mZ*vTh_tilde[p:p+q-1];
    decl vMu  = link1inv(eta1);
    decl vPhi = link2inv(eta2);
    decl vA   = vMu .* vPhi;
    decl vB   = (1.0-vMu) .* vPhi;

    decl vLR=zeros(iB,1), vW=zeros(iB,1), vSR=zeros(iB,1);
    decl b;
    decl vS0; fStartingValues(&vS0,mY,mX,mZ);   

    for (b=0; b<iB; ++b) {
        decl vYs = ranbeta(rows(mX),1,vA,vB);
        vYs = setbounds(vYs, 1e-8, 1.0 - 1e-8);

        decl vTb, dLb, vHb, dIb;
        decl cr = FitRestricted(&vTb,&dLb,vYs,mX,mZ,iColX,iColZ,vTh_tilde);
        decl cu = FitUnrestricted(&vHb,&dIb,vYs,mX,mZ,vTh_hat);

        if ((cr!=MAX_CONV && cr!=MAX_WEAK_CONV) ||
            (cu!=MAX_CONV && cu!=MAX_WEAK_CONV)) {
            vLR[b]=.NaN; vW[b]=.NaN; vSR[b]=.NaN; continue;
        }
        vLR[b] = StatLR(dIb,dLb);
        vW[b]  = StatWald(vHb,mX,mZ,iPos);
        vSR[b] = StatScore(vTb,vYs,mX,mZ,iPos);
    }
    amLR[0]=vLR; amW[0]=vW; amSR[0]=vSR;
}

/* ============================================================
   OneReplicaMC — uma réplica completa do Monte Carlo
   ============================================================ */
OneReplicaMC(const vTh_true, const mX, const mZ,
             const iColX, const iColZ, const iB,
             const crit90, const crit95, const crit99,
             const avRej)
{
    decl p=columns(mX), q=columns(mZ);
    decl iPos = PosGlobal(mX,iColX,iColZ);

    /* gera resposta */
    decl eta1 = mX*vTh_true[0:p-1];
    decl eta2 = mZ*vTh_true[p:p+q-1];
    decl vA   = link1inv(eta1) .* link2inv(eta2);
    decl vB   = (1.0-link1inv(eta1)) .* link2inv(eta2);
    decl vY   = ranbeta(rows(mX),1,vA,vB);
    vY = setbounds(vY, 1e-8, 1.0 - 1e-8);

    /* ajusta modelos */
    decl vS; fStartingValues(&vS,vY,mX,mZ);
    decl vH,dI,vT,dR;
    decl cu = FitUnrestricted(&vH,&dI,vY,mX,mZ,vS);
    decl cr = FitRestricted(&vT,&dR,vY,mX,mZ,iColX,iColZ,vS);

    if ((cu!=MAX_CONV && cu!=MAX_WEAK_CONV) ||
        (cr!=MAX_CONV && cr!=MAX_WEAK_CONV)) {
        avRej[0] = zeros(0,0); return;
    }

    /* estatísticas assintóticas */
    decl dLR = StatLR(dI,dR);
    decl dW  = StatWald(vH,mX,mZ,iPos);
    decl dSR = StatScore(vT,vY,mX,mZ,iPos);
    if (isdotnan(dW) || isdotnan(dSR)) {
        avRej[0] = zeros(0,0); return;
    }

    /* bootstrap */
    decl vLRb,vWb,vSRb;
    RunBootstrap(&vLRb,&vWb,&vSRb,vH,vT,vY,mX,mZ,iColX,iColZ,iB);
    
    decl vLRok = deleter(vLRb,isdotnan(vLRb));
    decl vWok  = deleter(vWb, isdotnan(vWb));
    decl vSRok = deleter(vSRb,isdotnan(vSRb));
    
    if (rows(vLRok)<5 || rows(vWok)<5 || rows(vSRok)<5) {
        avRej[0]=zeros(0,0); return;
    }
    decl pLR=BootPValue(dLR,vLRok);
    decl pW =BootPValue(dW, vWok);
    decl pSR=BootPValue(dSR,vSRok);

    /* matriz de prevenção de rejeição 6x3 */
    decl mR = zeros(6,3);
    decl vCrit = {crit90, crit95, crit99};
    decl vAlpha= {0.10,   0.05,   0.01};
    decl a;
    for (a=0; a<3; ++a) {
        mR[0][a] = (dLR > vCrit[a]) ? 1 : 0;    
        mR[1][a] = (dW  > vCrit[a]) ? 1 : 0;    
        mR[2][a] = (dSR > vCrit[a]) ? 1 : 0;    
        mR[3][a] = (pLR < vAlpha[a])? 1 : 0;    
        mR[4][a] = (pW  < vAlpha[a])? 1 : 0;    
        mR[5][a] = (pSR < vAlpha[a])? 1 : 0;    
    }
    avRej[0] = mR;
}

/* ============================================================
   WriteHeader
   ============================================================ */
WriteHeader(const fh, const sTitle)
{
    fprintln(fh, "===========================================================");
    fprintln(fh, "  ", sTitle);
    fprintln(fh, "  Modelo de Regressao Beta com Dispersao Variavel");
    fprintln(fh, "  Autores: Romulo B. Freitas & Daniel C.B. Lopez — UFPE");
    fprintln(fh, "===========================================================");
    fprintln(fh, "");
}

/* ============================================================
   FUNÇÕES DO MODELO
   ============================================================ */
link1(const m) {
    if(s_link1=="loglog")  return -log(-log(m));
    if(s_link1=="cloglog") return  log(-log(1.0-m));
    if(s_link1=="probit")  return  quann(m);
    if(s_link1=="cauchit") return  quancauchy(m);
    return log(m./(1.0-m));
}
link2(const m) {
    if(s_link2=="sqrt") return sqrt(m);
    return log(m);
}
link1inv(const m) {
    if(s_link1=="loglog")  return  exp(-exp(-m));
    if(s_link1=="cloglog") return  1.0-exp(-exp(m));
    if(s_link1=="probit")  return  probn(m);
    if(s_link1=="cauchit") return  probcauchy(m);
    return exp(m)./(exp(m)+1.0);
}
link2inv(const m) {
    if(s_link2=="sqrt") return m.^2.0;
    return exp(m);
}
link1deriv1(const m) {
    if(s_link1=="loglog")  return -1.0./(m.*log(m));
    if(s_link1=="cloglog") return -1.0./((1.0-m).*log(1.0-m));
    if(s_link1=="probit")  return  1.0./densn(quann(m));
    if(s_link1=="cauchit") return  1.0./denscauchy(quancauchy(m));
    return 1.0./(m-m.^2.0);
}
link1invderiv1(const m) {
    if(s_link1=="loglog")  return  exp(-m-exp(-m));
    if(s_link1=="cloglog") return  exp(m-exp(m));
    if(s_link1=="probit")  return  densn(m);
    if(s_link1=="cauchit") return  denscauchy(m);
    return exp(m)./((exp(m)+1.0).^2.0);
}
link2invderiv1(const m) {
    if(s_link2=="sqrt") return 2.0.*m;
    return exp(m);
}

fFisher(const amF, const vP, const mX, const mZ)
{
    decl p=columns(mX),q=columns(mZ),k=p+q;
    decl eta1=mX*vP[0:p-1], eta2=mZ*vP[p:k-1];
    decl mu=link1inv(eta1), phi=link2inv(eta2);
    decl mp=mu.*phi, mo=(1.0-mu).*phi;
    decl pp1=polygamma(phi,1),mpp=polygamma(mp,1),mop=polygamma(mo,1);
    decl l1=link1invderiv1(eta1), l2=link2invderiv1(eta2);
    decl aa=mop+mpp;
    decl bb=mop.*((1.0-mu).^2.0)+mpp.*(mu.^2.0)-pp1;
    decl wbb=(phi.^2.0).*aa.*(l1.^2.0);
    decl wdd=bb.*(l2.^2.0);
    decl wbd=phi.*(mu.*aa-mop).*l1.*l2;
    amF[0]=(mX'*(wbb.*mX)~mX'*(wbd.*mZ))|(mX'*(wbd.*mZ))'~mZ'*(wdd.*mZ);
}


fLogLik(const vP, const adF, const avS, const amH, const mY, const mX, const mZ)
{
    decl p = columns(mX), q = columns(mZ), k = p + q;
    
    // Diagnóstico rápido se vP explodir
    if (isdotnan(sumc(vP))) {
        print("fLogLik: theta contem NaN!\n", vP, "\n");
        adF[0] = -1e15; return 0;
    }

    decl eta1 = mX * vP[0:p-1], eta2 = mZ * vP[p:k-1];
    decl mu = link1inv(eta1), phi = link2inv(eta2);
    
    // Blindagem de NaNs na transformação
    if (isdotnan(sumc(mu)) || isdotnan(sumc(phi))) {
        adF[0] = -1e15; return 0;
    }

    decl mp = mu .* phi, mo = (1.0 - mu) .* phi;
    
    // Proteção final contra argumentos negativos na densbeta
    if (minc(mp) < 1e-8 || minc(mo) < 1e-8) {
        adF[0] = -1e15; return 0;
    }

    adF[0] = sumc(log(densbeta(mY, mp, mo)));
    
    if (isdotnan(adF[0]) || isdotinf(adF[0])) {
        adF[0] = -1e15; return 0;
    }
    
    /* ... (resto das funções de escore e hessiana permanecem iguais) */
    return 1;
}


fStartingValues(const vc, const Y, const X, const Z)
{
    decl n = rows(Y), p = columns(X);
    
    // Proteção contra Y nos extremos 0 ou 1
    decl Yadj = setbounds(Y, 1e-8, 1.0 - 1e-8);
    decl yt   = link1(Yadj);
    
    decl bo, do_;
    if (!olsc(yt, X, &bo)) bo = zeros(p, 1); // Caso OLS falhe
    
    decl e1 = X * bo;
    decl mh = link1inv(e1);
    decl res = yt - e1;
    decl s2 = sumsqrc(res) / (n - p);
    
    // Proteção contra divisões por zero ou valores absurdos
    decl phizero_temp = (mh .* (1.0 - mh)) ./ (s2 .* (link1deriv1(mh) .^ 2.0));
    
    // Substitui NaNs gerados por OLS e limita o range
    if (isdotnan(sumc(phizero_temp))) phizero_temp = 20.0 * ones(n, 1);
    decl ph = setbounds(phizero_temp, 0.01, 100.0);
    
    olsc(link2(ph), Z, &do_);
    vc[0] = bo | do_;
}