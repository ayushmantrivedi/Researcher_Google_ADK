; Mutable PolicySpace rules that self-update during Stage 3 Recursive Auditing.
; Every mutation is validated by the Python Kernel Gate and logged to SQLite rule_diffs.

(policy-min-trust 0.45)
(policy-min-sources-contested 2)
(policy-require-quant-check false)
(policy-secondary-penalty 0.15)
(policy-unsupported-penalty 0.25)

; Self-modifying rule: tighten contested triangulation requirement from 2 to 3
(= (escalate-contested-triangulation)
   (match &self (policy-min-sources-contested 2)
     (let* (
       ($_ (remove-atom &self (policy-min-sources-contested 2)))
       ($__ (add-atom &self (policy-min-sources-contested 3)))
     )
       (rule-updated policy-min-sources-contested 3))))

; Self-modifying rule: enable mandatory quant verification when numeric anomalies appear
(= (enable-quant-check)
   (match &self (policy-require-quant-check false)
     (let* (
       ($_ (remove-atom &self (policy-require-quant-check false)))
       ($__ (add-atom &self (policy-require-quant-check true)))
     )
       (rule-updated policy-require-quant-check true))))

; Self-modifying rule: downgrade a source's trust score after audit failure
(= (downgrade-source-trust $src $old-trust $new-trust)
   (match &self (source-trust $src $old-trust)
     (let* (
       ($_ (remove-atom &self (source-trust $src $old-trust)))
       ($__ (add-atom &self (source-trust $src $new-trust)))
     )
       (trust-updated $src $new-trust))))
