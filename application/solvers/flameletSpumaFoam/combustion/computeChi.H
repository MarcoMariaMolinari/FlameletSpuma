// Shared algebraic chi closure. Used after scalar transport and for the
// initial Chi. The table chi axis is the PDF-averaged local scalar
// dissipation rate, so the closure value is looked up directly.
    if (usePDF)
    {
        if (lesChi)
        {
            // Local filtered scalar dissipation (resolved molecular + SGS),
            // with the tabulated molecular diffusivity D (independent of local p).
            Chi =
                D*magSqrGradZ
              + Cchi_*(turbulence->nut()/Sct)*Zvar
                /(2.0*delta2Lim);

            // The variance sink is rho*chi_SGS in the convention used by
            // Cantera/Pitsch (chi=2*D*|grad Z|^2). Legacy stores half of this.
            if (consistentChi) Chi *= 2.0;
        }
        else
        {
            Chi = Cchi_*(turbulence->epsilon()/(turbulence->k() + kSmall))*Zvar;
        }
    }
    else
    {
        // Laminar molecular closure: chi = 2 D |grad Z|^2 (tabulated D).
        Chi = 2.0*D*magSqrGradZ;
        Chi.clamp_min(0.0);
    }
