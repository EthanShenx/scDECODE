"""Freeze an IPF discovery feature registry and build donor-aware method inputs on the server."""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from experiments.ipf_cells import source_paths
from experiments.ipf_pseudobulk import _read_features
from scdecode.benchmarks import _clustered_effect
from scdecode.core import Schema
from scdecode.estimate import adjusted_design, fit
from scdecode.summaries import DonorSummaries, summarize

DISCOVERY = ("GSE136831", "GSE141259")
REPLICATION = ("GSE135893", "GSE234197_young")
TYPES = ("AT2", "fibroblasts", "macrophages", "vascular endothelial")
REPORTERS = (("COL1A1", "COL1A2", "COL3A1"), ("LAMP1", "LAMP2", "CTSD"))
ANCHORS = "EPCAM SFTPC SFTPA1 SFTPB PECAM1 VWF EMCN CLDN5 PTPRC CD68 CSF1R MARCO DCN LUM PDGFRA".split()
NORMALIZERS = "RPLP0 RPLP1 RPL13A RPL32 RPL37A RPS18 RPS27A RPS19 RPS3A UBC PPIA HPRT1 PGK1 TBP YWHAZ GUSB".split()


def read(path):
    return pd.read_csv(path, sep="\t", dtype={"donor_id": str, "subject_id": str})


def save(table, path):
    table.to_csv(path, sep="\t", index=False)


def write_json(value, path):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def feature_map(root, series, registry):
    """Only exact stable IDs or unique release-113 symbols may identify a native feature."""
    species, (_, filename, _) = source_paths(root, series)
    features_file = root / "analysis/cells" / series / "features.tsv"
    if features_file.exists():
        features = read(features_file)
    else:
        raw = pd.read_csv(filename, sep="\t", header=None, dtype=str)
        header = raw.iloc[0,0].lower() == "ensembl_geneid"
        features = _read_features(filename, len(raw)-int(header))
    return map_features(features, registry, species)


def map_features(features, registry, species):
    ids = dict(zip(registry[species], registry.ortholog_id))
    unique = registry.loc[registry[species+"_symbol_unique"].eq(True)]
    symbols = dict(zip(unique[species+"_symbol"], unique.ortholog_id))
    native = features.feature_id.astype(str)
    direct = native.str.split(".", n=1, regex=False).str[0].map(ids)
    stable = native.str.match(r"^ENS(?:MUS)?G\d+(?:\.\d+)?$")
    guessed = native.map(symbols)
    mapped = direct.fillna(guessed.mask(stable))
    # A native field explicitly identifying another stable gene cannot be overridden by symbol.
    out = features.assign(gene=mapped, mapping=np.where(direct.notna(), "stable_id", "symbol"))
    out.loc[out.gene.isna(), "mapping"] = "unmapped"
    ambiguous = out.gene.notna() & out.gene.duplicated(keep=False)
    out.loc[ambiguous, "mapping"] = "duplicate_native_rows"
    out.loc[ambiguous, "gene"] = None
    return out


def metadata(root, series):
    tab = read(root / "qc/cells" / series / "cell_assignments.tsv.gz")
    tab = tab.rename(columns={"subject_id": "donor_id"})
    obs = tab.groupby(["donor_id", "cell_type", "arm"], as_index=False, observed=True).size().rename(columns={"size":"cells"})
    manifest = read(root / "qc/geo-libraries.tsv")
    clinical = manifest[manifest.series.eq(series) & manifest.retention.eq("eligible")].copy()
    clinical["age_years"] = pd.to_numeric(clinical.age, errors="coerce")
    clinical["donor_id"] = clinical.subject_id
    clinical = clinical[["donor_id", "age_years", "sex"]].drop_duplicates()
    if clinical.donor_id.duplicated().any():
        raise ValueError(f"{series} conflicting demographic entries")
    obs = obs.merge(clinical, how="left", on="donor_id", validate="many_to_one")
    obs["collection_site"] = pd.Series(None, index=obs.index, dtype=object)
    if series == "GSE135893":
        # Published subject prefixes identify recruitment centers. Both diagnoses are sampled at each.
        code = obs.donor_id.str.split(":").str[-1]
        obs["collection_site"] = np.select([code.str.startswith("VU"), code.str.startswith("T")],
                                          ["VU", "T"], default="unknown")
    obs["study"] = series
    obs["species"] = source_paths(root, series)[0]
    obs["condition"] = obs.arm.eq("case").astype(int)
    return obs


def keep_profiles(frame, types, shared_human=False):
    frame = frame.loc[frame.cells.ge(20) & frame.cell_type.isin(types)].copy()
    if shared_human:
        humans = frame.loc[frame.species.eq("human")].groupby("donor_id").cell_type.nunique()
        frame = frame.loc[frame.species.ne("human") | frame.donor_id.isin(humans[humans.eq(len(types))].index)]
    return frame.sort_values(["species", "cell_type", "donor_id"]).reset_index(drop=True)


def donor_counts(root, series, profiles, genes, mapping):
    cached = root / "analysis/cells" / series
    expression = sparse.load_npz(cached / "counts.npz")
    obs = read(cached / "obs.tsv.gz")
    obs = obs[["donor_id","cell_type","full_library_size"]]
    key = ["donor_id", "cell_type"]
    rows = pd.MultiIndex.from_frame(profiles[key]).get_indexer(pd.MultiIndex.from_frame(obs[key]))
    keep = rows >= 0
    pool = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.int64), (rows[keep],np.flatnonzero(keep))),
                             shape=(len(profiles),len(obs)))
    if not np.array_equal(np.asarray(pool.sum(axis=1)).ravel(), profiles.cells):
        raise ValueError("QC and cached cell indices differ")
    table = mapping.dropna(subset=["gene"]).set_index("gene")
    idx = table.loc[genes].row_index.to_numpy(dtype=int)-1
    totals = pool @ obs.full_library_size.to_numpy(np.int64)
    if np.any(totals <= 0):
        raise ValueError("Donor with zero total library")
    summed = (pool @ expression)[:, idx].toarray()
    return np.log2(1 + summed * (1e6 / totals[:,None])), totals


def pathway_values(profiles, values, genes, weights):
    positions = pd.Index(genes)
    columns = {}
    for name, group in weights.groupby("pathway"):
        cols = positions.get_indexer(group.gene)
        if (cols < 0).any():
            raise ValueError(f"Absent registered gene in {name}")
        columns[name] = values[:,cols] @ group.weight.to_numpy()
    wide = pd.DataFrame(columns)
    return pd.concat([profiles.reset_index(drop=True), wide],axis=1).melt(id_vars=profiles.columns.tolist(),
                                                                      var_name="pathway",value_name="value")


def transform(root, series_list, meta, genes, maps):
    frames, arrays = [], []
    for series in series_list:
        profiles = meta.loc[meta.study.eq(series)].reset_index(drop=True)
        values, totals = donor_counts(root, series, profiles, genes, maps[series])
        profiles["full_library_size"] = totals
        frames.append(profiles)
        arrays.append(values)
    return pd.concat(frames, ignore_index=True), np.vstack(arrays)


def make_design(root):
    directory = root / "analysis/design"
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / "design.lock.json").exists():
        raise FileExistsError("Existing discovery design lock")
    registry = read(root / "references/registry/orthologs.tsv")
    members = read(root / "references/registry/membership.tsv")
    maps = {s:feature_map(root, s, registry) for s in (*DISCOVERY,*REPLICATION)}
    for s, table in maps.items():
        save(table, directory / f"{s}_feature_map.tsv")
    map_shared = set.intersection(*(set(t.gene.dropna()) for t in maps.values()))
    genes = sorted(map_shared)
    meta = pd.concat([metadata(root, s) for s in (*DISCOVERY,*REPLICATION)], ignore_index=True)
    support = meta.loc[meta.cells.ge(20)].groupby(["study","species","cell_type","arm"]).donor_id.nunique()
    support = support.reindex(pd.MultiIndex.from_tuples([(s,source_paths(root,s)[0],c,a)
           for s in (*DISCOVERY,*REPLICATION) for c in TYPES for a in ("case","control")], names=support.index.names), fill_value=0)
    save(support.rename("donors").reset_index(), directory / "eligibility.tsv")
    # Trainable types set the native multiblock reference. Blind external support sets evaluation types.
    train_types = [c for c in TYPES if support.loc[(list(DISCOVERY),slice(None),c,slice(None))].min() >= 3]
    test_types = [c for c in train_types if support.loc[(list(REPLICATION),slice(None),c,slice(None))].min() >= 3]
    if not train_types:
        raise ValueError("No cell class supported for discovery")
    discovery = keep_profiles(meta.loc[meta.study.isin(DISCOVERY)], train_types, True)
    cov = {"human":["sex","age_years"],"mouse":[]}
    ds = discovery.loc[discovery.species.eq("human")].drop_duplicates("donor_id").reset_index(drop=True)
    adjusted_design(ds, covariates=cov["human"], min_donors=3)
    test_meta = keep_profiles(meta.loc[meta.study.isin(REPLICATION)], train_types)
    save(test_meta, directory / "replication_profiles.tsv")
    save(meta, directory / "donor_support_all.tsv")
    registered = {"cell_types":train_types,"replication_cell_types":test_types,
                 "covariates":cov,"replication_covariates":{"human":["collection_site"],"mouse":[]},
                 "depth":"Full-library log2(CP10K+1) single-cell, log2(CPM+1) donor pseudobulk",
                 "panel_covariates":[],"panel_covariate_reason":"The fixed decoder has species and condition. Additional clinical variables are evaluated in a donor-level sensitivity.",
                 "replication_bootstrap_strata":{"human":["collection_site"],"mouse":[]},
                 "calibration_replicates_per_scenario":2000,"seed":42}
    write_json(registered, directory / "discovery_design.json")
    profiles, values = transform(root, DISCOVERY, discovery, genes, maps)
    profiles.insert(0,"profile_index",range(len(profiles)))
    use = np.ones(len(genes),bool)
    detect = []
    for (species,cell), g in profiles.groupby(["species","cell_type"]):
        block = values[g.index]
        # Blind threshold of CPM >=1 in at least three distinct donors of each discovery species/class.
        use &= (block >= 1).sum(axis=0) >= 3
        detect.append((block > 0).mean(axis=0))
    eligible = set(np.asarray(genes)[use])
    detected = dict(zip(genes,np.mean(detect,axis=0)))
    save(pd.DataFrame({"gene":genes,"passes":use,"discovery_detection":np.mean(detect,axis=0)}),
         directory / "discovery_gene_filter.tsv")
    listed = members.loc[members.status.eq("mapped") & members.human_gene_id.isin(eligible),
                         ["pathway","human_gene_id"]].rename(columns={"human_gene_id":"gene"})
    coverage = members.groupby("pathway").size().rename("original").to_frame()
    coverage["eligible"] = listed.groupby("pathway").size().reindex(coverage.index,fill_value=0)
    coverage["passes"] = (coverage.eligible>=10)&(4*coverage.eligible>=coverage.original)
    save(coverage.reset_index(), directory / "pathway_coverage.tsv")
    weights = listed.loc[listed.pathway.isin(coverage.index[coverage.passes])].copy()
    weights["weight"] = 1/weights.groupby("pathway").gene.transform("size")
    save(weights, directory / "weights.tsv")
    universe = pd.MultiIndex.from_product([train_types,sorted(weights.pathway.unique())],names=["cell_type","pathway"]).to_frame(index=False)
    save(universe, directory / "universe.tsv")
    save(universe.loc[universe.cell_type.isin(test_types)],directory/"replication_universe.tsv")
    primary_genes = sorted(weights.gene.unique())
    selected = pd.Index(genes).get_indexer(primary_genes)
    np.savez_compressed(directory / "discovery_gene_logcpm.npz", genes=np.array(primary_genes),values=values[:,selected])
    save(profiles, directory / "discovery_profiles.tsv")
    save(pathway_values(profiles,values[:,selected],primary_genes,weights),directory/"discovery_pathways.tsv")
    sym = registry[registry.human_symbol_unique & registry.ortholog_id.isin(map_shared)].set_index("human_symbol").ortholog_id
    groups = [[sym[s] for s in module if s in sym] for module in REPORTERS]
    if any(len(g)!=len(reporter) for g,reporter in zip(groups,REPORTERS)):
        raise ValueError("A preset reporter module lacks a unique assay mapping")
    normalize = [sym[s] for s in NORMALIZERS if s in sym]
    anchors = [sym[s] for s in ANCHORS if s in sym]
    reserved = set(normalize+anchors+sum(groups,[]))
    cand = weights.loc[~weights.gene.isin(reserved),["pathway","gene"]].copy()
    # Equal external sets contribute their 12 most widely detected eligible discovery genes,
    # with canonical ID as deterministic tiebreaker. Every method uses the resulting union.
    ranked = cand.assign(detection=cand.gene.map(detected)).sort_values(["pathway","detection","gene"],ascending=[True,False,True])
    allowed = set(ranked.groupby("pathway").head(12).gene)
    cand = cand[cand.gene.isin(allowed)]
    # Register up to one disjoint candidate triplet per Hallmark from discovery detection alone.
    # The reporter modules stay complete and separate. Each eligible candidate remains individually selectable.
    candidate_modules = []
    used = set()
    for _, block in ranked.loc[ranked.gene.isin(allowed)].groupby("pathway",sort=True):
        trio = [x for x in block.gene if x not in used][:3]
        if len(trio)==3:
            candidate_modules.append(trio)
            used.update(trio)
    roles = {"candidates":sorted(allowed),"normalizers":normalize,"anchors":anchors,"reporter_modules":groups,
             "states":{c:[c] for c in (test_types or train_types)},"candidate_modules":candidate_modules,"covariates":[]}
    write_json(roles,directory/"roles.json")
    save(cand,directory/"candidate_members.tsv")
    files = [f for f in directory.iterdir() if f.is_file()]
    write_json({"files":{f.name:sha(f) for f in files},"registered_cohorts":[*DISCOVERY,*REPLICATION]},
               directory/"design.lock.json")
    print(registered, "pathways", len(coverage[coverage.passes]),"genes",len(primary_genes),"candidates",len(allowed),flush=True)


def acquisition(root, series_list, profiles, columns, directory, cov):
    blocks, obs = [], []
    for s in series_list:
        cache = root / "analysis/cells" / s
        mapping = read(directory / f"{s}_feature_map.tsv").dropna(subset=["gene"]).set_index("gene")
        selected = mapping.loc[columns].row_index.to_numpy(int)-1
        allobs = read(cache / "obs.tsv.gz")
        profile = profiles.loc[profiles.study.eq(s)]
        keys = ["donor_id","cell_type"]
        index = pd.MultiIndex.from_frame(profile[keys]).get_indexer(pd.MultiIndex.from_frame(allobs[keys]))
        keep = np.flatnonzero(index>=0)
        gene_matrix = sparse.load_npz(cache/"counts.npz")[keep][:,selected].tocsr()
        meta = allobs.iloc[keep].reset_index(drop=True)
        for name in cov:
            meta[name] = profile.iloc[index[keep]][name].to_numpy()
        blocks.append(gene_matrix)
        obs.append(meta)
    return sparse.vstack(blocks,format="csr"), pd.concat(obs,ignore_index=True)


def cells_and_effects(root, part):
    d = root/"analysis/design"
    lock = json.loads((d/"design.lock.json").read_text())
    for file, expected in lock["files"].items():
        if sha(d/file) != expected:
            raise ValueError(f"Design changed: {file}")
    out = root/"analysis"/part
    out.mkdir(exist_ok=True,parents=True)
    reg = json.loads((d/"discovery_design.json").read_text())
    roles = json.loads((d/"roles.json").read_text())
    profiles = read(d/("discovery_profiles.tsv" if part=="discovery" else "replication_profiles.tsv"))
    genes = np.load(d/"discovery_gene_logcpm.npz")["genes"].tolist()
    weights = read(d/"weights.tsv")
    columns = list(dict.fromkeys(genes+roles["normalizers"]+roles["anchors"]+sum(roles["reporter_modules"],[])))
    series = DISCOVERY if part=="discovery" else REPLICATION
    cov = reg["covariates"] if part=="discovery" else reg["replication_covariates"]
    matrix,obs = acquisition(root,series,profiles,columns,d, sorted(set(sum(cov.values(),[]))))
    idx = pd.Index(columns)
    normal = idx.get_indexer(roles["normalizers"])
    panel_features = sorted(set(roles["candidates"] + roles["anchors"] + roles["normalizers"] + sum(roles["reporter_modules"],[])))
    panel_keep = (np.asarray(matrix[:,normal].sum(axis=1)).ravel() > 0) & obs.cell_type.isin(roles["states"]).to_numpy()
    pobs = obs.loc[panel_keep,["species","condition","donor_id","study","cell_type","state","barcode"]].copy()
    pobs.index = pobs.study.astype(str) + "|" + pobs.barcode.astype(str)
    if not pobs.index.is_unique:
        raise ValueError("Panel acquisition cell identifier collision")
    save(obs.assign(retained=panel_keep).groupby(["study","donor_id","condition","cell_type"]).retained.agg(["size","sum"]).reset_index(),
         out/"panel_cell_filter.tsv")
    ad.AnnData(X=matrix[panel_keep][:,idx.get_indexer(panel_features)],obs=pobs,var=pd.DataFrame(index=panel_features)).write_h5ad(out/"panels.h5ad")
    if part == "replication":
        maps = {s:read(d/f"{s}_feature_map.tsv") for s in series}
        profile,values = transform(root,series,profiles,genes,maps)
        save(pathway_values(profile,values,genes,weights),out/"external_pathways.tsv")
        return
    donor_values = np.load(d/"discovery_gene_logcpm.npz")["values"]
    effects = []
    harmonized = []
    for cell in reg["cell_types"]:
        schema = Schema((cell,),((cell,),),tuple(genes),(),(True,))
        species_summaries = []
        all_covariates = sorted(set(sum(cov.values(), [])))
        for species, labels in cov.items():
            row = (obs.cell_type.eq(cell)&obs.species.eq(species)).to_numpy()
            x = matrix[row][:,idx.get_indexer(genes)].astype(float)
            depths = obs.loc[row,"full_library_size"].to_numpy()
            if np.any(depths<=0):
                raise ValueError("Zero full cell library")
            x = x.multiply((1e4/depths)[:,None]).tocsr()
            x.data = np.log2(1+x.data)
            ds = summarize(x,obs.loc[row].reset_index(drop=True),schema,covariates=("study",*labels),min_cells=20)
            # Keep donor weighting, covariates and cells fixed while using the pseudobulk CPM depth.
            x.data=np.log2(1+100*np.expm1(x.data*np.log(2)))
            alt = summarize(x,obs.loc[row].reset_index(drop=True),schema,covariates=("study",*labels),min_cells=20)
            design = adjusted_design(alt.obs,covariates=labels,min_donors=3)
            standard = design.weights @ alt.mean[design.rows,0,:]
            harmonized.append(pd.DataFrame({"method":"scDECODE","cell_type":cell,"species":species,
                                            "gene":genes,"effect":standard[1]-standard[0]}))
            if not np.isfinite(ds.mean).all():
                raise ValueError("Discovery unit differs between single-cell and donor designs")
            # A donor covariate that applies to one species is constant in the other.
            for label in set(all_covariates) - set(labels):
                ds.obs[label] = 0.0 if label == "age_years" else "inapplicable"
            species_summaries.append(ds)
            pr = profiles.loc[profiles.cell_type.eq(cell)&profiles.species.eq(species)]
            pb,_,_,_ = _clustered_effect(donor_values[pr.index],pr.reset_index(drop=True),labels,"study",3)
            effects.append(pd.DataFrame({"method":"pseudobulk","cell_type":cell,"species":species,"gene":genes,"effect":pb}))
            save(pd.DataFrame(ds.mean[:,0,:],columns=genes).assign(donor_id=ds.obs.donor_id),
                 out/f'{species}_{cell.replace(" ","_")}_donor_means.tsv.gz')
        combined = DonorSummaries(pd.concat([v.obs for v in species_summaries],ignore_index=True),
                                  *(np.concatenate([getattr(v,k) for v in species_summaries])
                                    for k in ("counts","mean","log_sd","dependence")))
        fitted = fit(combined,schema,species=("human","mouse"),covariates=all_covariates,references=(.5,),min_donors=3)
        if not all(fitted.schema.supported):
            raise ValueError(f"Native fitted conditional mean unsupported for {cell}")
        for sp in fitted.species:
            effect = fitted.cases[sp].mean[0] - fitted.controls[sp].mean[0]
            effects.append(pd.DataFrame({"method":"scDECODE","cell_type":cell,"species":sp,"gene":genes,"effect":effect}))
    merged = pd.concat(effects).pivot(index=["method","cell_type","gene"],columns="species",values="effect").reset_index()
    save(merged,out/"effects.tsv")
    h = pd.concat(harmonized).pivot(index=["method","cell_type","gene"],columns="species",values="effect").reset_index()
    save(h,out/"cpm_sensitivity_effects.tsv")
    save(merged.loc[merged.gene.isin(roles["candidates"])],out/"candidate_effects.tsv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("part",choices=["design","discovery","replication"])
    args = p.parse_args()
    if args.part=="design":
        make_design(args.root)
    else:
        cells_and_effects(args.root,args.part)
