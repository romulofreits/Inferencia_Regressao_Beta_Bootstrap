

#include <oxstd.oxh>
#include <oxprob.oxh>
#import <maximize>

// configuração global
static decl s_link1 = "logit"; // função de ligação para a média
static decl s_link2 = "log"; // função de ligação para o parâmetro de precisão

// protótipos de funções
link1(const m1);
link2(const m2);
link1inv(const m1);
link2inv(const m2);
link1deriv1(const m1);
link2deriv1(const m2);
link1invderiv1(const m1);
link2invderiv1(const m2);
fFisher(const amFisher, const vP, const Y, const X, const Z);
fLogLik(const vP, const adFunc, const avScore, const amHess, const mY, const mX, const mZ);
fStartingValues(const vcoef, const Y, const X, const Z);

main()
{
    decl ir, data, in, dfunc, vp;
    decl exectime = timer();
    
    // 1. Carregamento dos dados
    data = loadmat("dados_aplicacao.mat");
    in = rows(data);
    
    // 2. Extração e transformação das variáveis
    decl x2  = data[][0]; 
    decl y = data[][1]; 
    decl log_x2 = log(x2); 
    
    // 3. Montagem das matrizes de regressores (X para a média, Z para a precisão)
    // Ambas recebem o vetor de intercepto (1.0) e a covariável transformada log(x2)
    decl mX = 1.0 ~ log_x2; // Submodelo de mu:   beta_1  + beta_2*log(x2)
    decl mZ = 1.0 ~ log_x2; // Submodelo de phi:  gamma_1 + gamma_2*log(x2)
    decl mY = y;

    // 4. Chutes iniciais e maximização
    fStartingValues(&vp, mY, mX, mZ);
    
    // Encapsulamento da log-verossimilhança para o otimizador MaxBFGS
    decl fn_loglik = [=](const vP, const adFunc, const avScore, const amHess)
    {
        return fLogLik(vP, adFunc, avScore, amHess, mY, mX, mZ);
    };

    // Maximização da log-verossimilhança
    ir = MaxBFGS(fn_loglik, &vp, &dfunc, 0, FALSE);
    
    if(ir != MAX_WEAK_CONV && ir != MAX_CONV){
        print("WARNING: convergence failure!\n\n");
    }
    
    // 5. Matriz de Informação de Fisher, erros padrão e estatísticas Z
    decl mFisher;
    fFisher(&mFisher, vp, mY, mX, mZ);
    decl mFisherInv = invert(mFisher);

    decl se = sqrt(diagonal(mFisherInv))';
    decl zstats = vp ./ se;
    decl zpvalues = 2.0*(1.0 - probn(fabs(zstats)));

    // 6. Impressão dos resultados
    print("\n");
    println("\t\t OX PROGRAM: ", oxfilename(0));
    println("\t\t OX VERSION: ", oxversion());
    println("\t\t SAMPLE SIZE: ", in);
    print("\n");
    println("mean link function: ", s_link1);
    println("precision link function: ", s_link2);

    println("\nconvergence: ", MaxConvergenceMsg(ir));
    println("parameter estimates, standard errors, z statistics, z p-values: \n",
        "% 12.6f", "%c", {"estimate", "se", "z stat", "p-value"}, vp~se~zstats~zpvalues);

    println("\nEXECUTION TIME: ", timespan(exectime));
}

/*** FUNÇÕES ***/

	link1(const m1) {
	decl temp1;
	if(s_link1 == "loglog") temp1 = -log(-log(m1));
	else if(s_link1 == "cloglog") temp1 = log(-log(1.0 - m1));
	else if (s_link1 == "probit") temp1 = quann(m1);
	else if (s_link1 == "cauchit") temp1 = quancauchy(m1);
	else temp1 = log(m1 ./ (1.0 - m1));
	return(temp1);
}


link2(const m2) {
	decl temp2;
	if(s_link2 == "log") temp2 = log(m2);
	else temp2 = sqrt(m2);
	return(temp2);
}


link1inv(const m1) {
	decl temp1;
	if(s_link1 == "loglog") temp1 = exp(-exp(-m1));
	else if(s_link1 == "cloglog") temp1 = 1.0 - exp(-exp(m1));
	else if (s_link1 == "probit") temp1 = probn(m1);
	else if (s_link1 == "cauchit") temp1 = probcauchy(m1);
	else temp1 = exp(m1) ./ (exp(m1) + 1.0);
	return(temp1);
}


link2inv(const m2) {
	decl temp2;
	if(s_link2 == "log") temp2 = exp(m2);
	else temp2 = (m2 .* m2);
	return(temp2);
}


link1deriv1(const m1) {
	decl temp1;
	if(s_link1 == "loglog") temp1 = -1.0 ./ (m1 .* log(m1));
	else if(s_link1 == "cloglog") temp1 = -1.0 ./ ((1.0-m1) .* log(1.0-m1));
	else if (s_link1 == "probit") temp1 = 1.0 ./ densn(quann(m1));
	else if (s_link1 == "cauchit") temp1 = 1.0 ./ denscauchy(quancauchy(m1));
	else temp1 = 1.0 ./ (m1 - m1 .^2);
	return(temp1);
}

link2deriv1(const m2) {
	decl temp2;
	if(s_link2 == "log") temp2 = 1.0 ./ m2;
	else temp2 = (0.5 * m2 .^ (-0.5));
	return(temp2);
}


link1invderiv1(const m1) {
	decl temp1;
	if(s_link1 == "loglog") temp1 = exp(-m1 - exp(-m1));
	else if(s_link1 == "cloglog") temp1 = exp(m1 - exp(m1));
	else if (s_link1 == "probit") temp1 = densn(m1);
	else if (s_link1 == "cauchit") temp1 = denscauchy(m1);
	else temp1 = exp(m1) ./ ((exp(m1) + 1.0) .^ 2.0);
	return(temp1);
}

link2invderiv1(const m2) {
	decl temp2;
	if(s_link2 == "log") temp2 = exp(m2);
	else temp2 = (2.0 * m2);
	return(temp2);
}


// Fisher’s Information Matrix (Optimized - No diag matrices)
fFisher(const amFisher, const vP, const Y, const X, const Z)
{
	decl p = columns(X);
	decl q = columns(Z);
	decl k = p + q;
	decl eta1 = X * vP[0:p-1];
	decl eta2 = Z * vP[p:k-1];
	decl mu = link1inv(eta1);
	decl phi = link2inv(eta2);
	decl muphi = mu .* phi;
	decl muphione = (1.0 - mu) .* phi;
	decl polyphi1 = polygamma(phi, 1);
	decl polymuphi1 = polygamma(muphi, 1);
	decl polymuphione1 = polygamma(muphione, 1);
	decl l1id1 = link1invderiv1(eta1);
	decl l2id1 = link2invderiv1(eta2);
	decl aa = polymuphione1 + polymuphi1;
	decl bb = polymuphione1 .* ((1 - mu) .^ 2.0) + polymuphi1 .* (mu .^ 2.0) - polyphi1;
	
	// Vectorized diagonal weights
	decl w_bb = (phi .^ 2.0) .* aa .* (l1id1 .^ 2.0);
	decl w_dd = bb .* (l2id1 .^ 2.0);
	decl w_bd = phi .* (mu .* aa - polymuphione1) .* l1id1 .* l2id1;
	
	// Direct block matrix multiplications
	decl Fisher_BB = X' * (w_bb .* X);
	decl Fisher_BD = X' * (w_bd .* Z);
	decl Fisher_DD = Z' * (w_dd .* Z);
	
	amFisher[0] = (Fisher_BB ~ Fisher_BD) | (Fisher_BD' ~ Fisher_DD);
}


// Log-Likelihood function
fLogLik(const vP, const adFunc, const avScore, const amHess, const mY, const mX, const mZ)
{
	decl p = columns(mX);
	decl q = columns(mZ);
	decl k = p + q;
	decl eta1 = mX * vP[0:p-1];
	decl eta2 = mZ * vP[p:k-1];
	decl mu = link1inv(eta1);
	decl phi = link2inv(eta2);
	decl muphi = mu .* phi;
	decl muphione = (1.0 - mu) .* phi;
	decl oneminusylog = log(1.0 - mY);
	
	// Function evaluation
	adFunc[0] = sumc(log(densbeta(mY, muphi, muphione)));
	if(avScore)
	{
		decl ystar = log(mY ./ (1.0 - mY));
		decl polymuphine0 = polygamma(muphione, 0);
		decl mustar = polygamma(muphi, 0) - polymuphine0;
		decl diffstar = ystar - mustar;
		decl nu = mu .* diffstar + polygamma(phi, 0) - polymuphine0 + oneminusylog;
		decl l1id1 = link1invderiv1(eta1);
		decl l2id1 = link2invderiv1(eta2);
		
		// Vectorized score equations (No diag structures)
		decl Ubeta = mX' * (phi .* l1id1 .* diffstar);
		decl Udelta = mZ' * (l2id1 .* nu);
		(avScore[0]) = (Ubeta | Udelta);
	}
	if(amHess)
	{
		decl polyphi1 = polygamma(phi, 1);
		decl polymuphi1 = polygamma(muphi, 1);
		decl polymuphione1 = polygamma(muphione, 1);
		
		decl l1id1 = link1invderiv1(eta1);
		decl l2id1 = link2invderiv1(eta2);
		
		decl aa = polymuphione1 + polymuphi1;
		decl bb = polymuphione1 .* ((1 - mu) .^ 2.0) + polymuphi1 .* (mu .^ 2.0) - polyphi1;
		
		decl w_bb = (phi .^ 2.0) .* aa .* (l1id1 .^ 2.0);
		decl w_dd = bb .* (l2id1 .^ 2.0);
		decl w_bd = phi .* (mu .* aa - polymuphione1) .* l1id1 .* l2id1;
		
		decl Hess_BB = mX' * (w_bb .* mX);
		decl Hess_BD = mX' * (w_bd .* mZ);
		decl Hess_DD = mZ' * (w_dd .* mZ);
		
		(amHess[0]) = -((Hess_BB ~ Hess_BD) | (Hess_BD' ~ Hess_DD));
	}

	if(isdotnan(adFunc) || isdotinf(adFunc))
		return 0;
	else
		return 1;
}

/* On starting values: See Espinheira, P.; Ferrari, S.L.P.; Cribari-Neto (2011)
Diagnostic tools in beta regression with varying dispersion. Statistica
Neerlandica, 65(3), 337{351. In particular, see pages 349-350. */


// Starting values (Using local variables)
fStartingValues(const vcoef, const Y, const X, const Z)
{
	decl in = rows(Y);
	decl p = columns(X);
	decl ytrans = link1(Y);
	decl bols, dols;
	olsc(ytrans, X, &bols);
	decl eta1hat = X * bols;
	decl muhat = link1inv(eta1hat);
	decl resid = ytrans - eta1hat;
	decl phizero = (muhat .* (1.0 - muhat)) ./ (sumsqrc(resid) ./ ((in - p) * (link1deriv1(muhat) .^ 2.0)));
	decl phitrans = link2(phizero);
	olsc(phitrans, Z, &dols);

	(vcoef[0]) = (bols | dols);

}