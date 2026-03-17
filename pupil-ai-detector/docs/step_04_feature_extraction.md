# Step 04 - Feature Extraction

## Status
Completed

## Implemented In
- backend/feature_extractor.py

## What Was Implemented
- Left and right radius signal cleaning and alignment.
- Diameter conversion from radii.
- Inter-pupil diameter difference.
- Contraction speed from negative slope peak.
- Dilation speed from positive slope peak.
- Reaction time estimation after stimulus time.
- Stable defaults for short or missing signals.

## Main Function
- extract_features(left_radii, right_radii, timestamps=None, stimulus_time=0.0)

## Output Vector Order
1. left_pupil_diameter
2. right_pupil_diameter
3. difference_between_pupils
4. contraction_speed
5. dilation_speed
6. reaction_time
