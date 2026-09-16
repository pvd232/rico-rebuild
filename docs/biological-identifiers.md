# Biological identifiers

MANTRA resolves every gene axis through one `GeneCatalog`. Each `GeneIdentity`
contains:

- the stable HGNC identifier;
- the current HGNC-approved symbol;
- optional Ensembl Gene and Entrez Gene identifiers;
- the explicit gene biotype, including pseudogene classes;
- previous or alternative symbols used by source datasets.

The catalog rejects duplicate HGNC, Ensembl, or Entrez identifiers. It also
rejects any approved-symbol or alias collision across genes. An Ensembl
transcript accession cannot enter the Ensembl gene field.

This is the biological identity table. Experimental identifiers—cell barcode,
perturbation label, transcript label, and guide pair—remain source annotations
on the atlas and are not fields on `GeneIdentity`.
