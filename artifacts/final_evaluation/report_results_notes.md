# AIP304 Coursework 2: results notes

Option 1: predict one of 43 host-disease categories from a single RGB image. M0 predicts the training-set majority class; M1 trains only the ResNet-18 classifier; M2 fine-tunes ResNet-18; M3 repeats M2 with inverse-square-root class weighting in the training loss.

| Model | Best epoch | Validation Macro-F1 | Test Macro-F1 | Test accuracy | Test balanced accuracy |
|---|---:|---:|---:|---:|---:|
| M0 | N/A | 0.0032 | 0.0034 | 8.00% | 2.33% |
| M1 | 19 | 0.6272 | 0.5598 | 60.38% | 55.08% |
| M2 | 17 | 0.6218 | 0.6091 | 65.00% | 60.44% |
| M3 | 6 | 0.6423 | 0.5943 | 65.50% | 60.93% |

M3 was selected using validation Macro-F1 before evaluating the 800 test images. Relative to M2, class weighting raised validation Macro-F1 by 2.05 percentage points. On the test set, M3 correctly classified four more images than M2 (524 versus 520) and raised balanced accuracy by 0.49 points, but its Macro-F1 was 1.48 points lower. The two metrics can move differently: balanced accuracy averages recall, while Macro-F1 also accounts for precision. The class-weighting gain did not transfer to the primary test metric in this single-seed comparison. Retain M3 as the validation-selected model and report M2's higher test Macro-F1 as a comparison result.

Use the saved confusion counts and cases for error analysis:

- The most frequent directed M3 error was wheat powdery mildew predicted as corn northern leaf blight (8 of 34). A within-host example was tomato septoria leaf spot predicted as tomato bacterial leaf spot (6 of 18).
- For wheat bacterial leaf streak (black chaff), M3 correctly classified none of 18 examples. It predicted wheat stripe rust 6 times and wheat septoria blotch 5 times. Inspect the photos before attributing the confusion to visual similarity.
- One gallery example of tomato bacterial leaf spot was predicted as apple scab with a softmax score of 0.9972. Use it to show that a large model score does not guarantee a correct prediction. The gallery deliberately selects high-scoring cases and does not estimate the frequency of such errors.

Data evidence: the versioned PlantSeg v7 record is DOI 10.5281/zenodo.17719108. The official ZIP checksum, released metadata and all 4,349 coursework RGB files were checked; see release_verification.json in artifacts/data_cleaning. After excluding all members of exact duplicate groups, 4,020 images remained (2,780 train, 440 validation, 800 test). Possible near-duplicates were not checked; record this as a limitation. The original cleaning summary records the status at the time of the audit; the separate release evidence records the subsequent verification.

Report assets: final_evaluation/test_comparison.csv, top_test_confusions.csv and prediction_gallery.png, with the complete per-class results and confusion matrices in the corresponding model folders. Notebook sections 22-24 generate these outputs. Use a small, legible subset of the complete matrix in the five-page report if needed, and keep the full matrix in the notebook. Verify figure regeneration in a fresh Colab or Kaggle session before submission.
