; Immutable MeTTa Kernel Axioms for Outer-DAG Lock & Recursive Provenance Auditing
; Protected by Python Kernel Gate: policy mutations cannot overwrite these axioms.

(kernel-max-audit-depth 5)
(kernel-max-audit-rounds 3)

; Check if a source belongs to a valid node in the locked DAG
(= (source-in-dag $src)
   (match &self (source-dag-node $src $node)
     (match &self (dag-node $node) True)))

; Flag unsupported verbatim quote entailment
(= (claim-direct-status $claim)
   (match &self (claim-entailment $claim UNSUPPORTED)
     (audit-issue $claim UNSUPPORTED_QUOTE "Claim failed verbatim quote entailment.")))

; Flag potential hidden confounders among UNREVIEWED sources matching a topic
(= (find-unreviewed-bridges $topic)
   (match &self (source-status $src UNREVIEWED)
     (match &self (source-topic $src $topic)
       (bridge-candidate $src $topic))))

; Detect unresolved empirical, scope, or temporal conflicts
(= (find-claim-conflicts)
   (match &self (claim-conflict $c1 $c2 $kind)
     (conflict-alert $c1 $c2 $kind)))

; Recursive provenance walker: follows (derived-from $c $parent) up to depth 0
(= (walk-origin $claim 0)
   (provenance-result $claim MAX_DEPTH_REACHED))

(= (walk-origin $claim $depth)
   (let $parents (collapse (match &self (derived-from $claim $p) $p))
     (if (== $parents ())
         (match &self (claim-source $claim $src)
           (match &self (source-tier $src $tier)
             (provenance-result $claim $src $tier)))
         (let* (($parent (car-atom $parents))
                ($next (- $depth 1)))
           (if (== $parent $claim)
               (provenance-result $claim CIRCULAR_CITATION)
               (walk-origin $parent $next))))))
