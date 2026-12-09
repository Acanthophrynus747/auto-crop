Auto Cropper — Software Specification

Working title; application name is undecided.

1. Overview

A desktop GUI application for reviewing, cropping, and enhancing batches of photographs, primarily wildlife photography (particularly birds).

The application imports a folder of images, uses object detection to identify birds, and automatically proposes an optimized crop and image adjustments. The user then reviews each image individually, accepting it, rejecting it, or making manual adjustments.

Once the review is complete, the application exports all accepted images, preserving their final edits and applying any requested metadata changes.

The application should also eventually support importing GPS tracks from eBird to automatically determine and assign geographic coordinates to photographs based on their timestamps.

Core Objectives

- Efficiently review large collections of photographs.
- Automatically detect subjects and propose appropriate crops.
- Automatically optimize exposure and contrast.
- Provide precise manual control over cropping and image adjustments.
- Support convenient metadata editing, particularly geographic information.
- Preserve original images and metadata wherever possible.
- Eventually support automatic geotagging using imported GPS tracks.
- Eventually support reusable crop aspect-ratio presets.

2. Image Import and Processing

2.1 Importing Images

- The user can select a folder containing images to import.
- Support common photographic formats, at minimum JPEG, PNG, and TIFF.
- Support additional formats such as WebP where practical.
- Automatically identify supported images within the selected folder.
- Skip unsupported files without interrupting the import process.
- Display processing progress when importing large collections.

2.2 Automatic Object Detection

- Process each imported image using object detection to identify birds.
- Identify the approximate location and boundaries of detected birds.
- When multiple birds are detected, attempt to identify the primary subject and prioritize it when generating the crop.
- Use the detected subject to calculate an automatically proposed crop.
- The crop should emphasize the subject while retaining an appropriate amount of surrounding context.
- Avoid unnecessarily cutting off important parts of the bird, such as its head, beak, wings, or tail.

2.3 Automatic Image Enhancement

Automatically propose exposure and contrast adjustments for each image.

- Adjust exposure to improve overall brightness.
- Adjust contrast to improve subject visibility and image definition.
- Avoid unnecessarily clipping highlights or crushing shadows.
- Prioritize natural-looking photographs over aggressive processing.

Automatic adjustments should serve as editable starting points rather than permanent changes.

3. Image Review Interface

3.1 General Workflow

The user reviews images individually through a central image-viewing interface.

For each image, the user can:

1. Accept the image as currently edited.
2. Reject the image.
3. Make manual adjustments before accepting or rejecting it.

Acceptance and rejection rules:

- An image is considered accepted only when the user explicitly accepts it.
- Any image that has not been accepted is considered rejected for export purposes.
- Rejecting an image should allow the user to continue to the next image.
- The application should visually distinguish accepted, rejected, and unreviewed images.

3.2 Image Navigation

The user should be able to navigate between imported images without accepting or rejecting them.

Keyboard controls:

Key| Action
"Q"| Move to the next image without accepting it
"←"| Move to the previous image without changing its status
"→"| Move to the next image without changing its status
"E"| Accept the current image and automatically move to the next image

Navigation must not accidentally change an image's acceptance status.

All navigation functionality must also be accessible through visible on-screen controls.

3.3 Manual Crop Adjustment

The user must be able to manually adjust the automatically proposed crop.

Required functionality:

- Move the crop area using the mouse.
- Resize the crop area using the mouse.
- Use the scroll wheel to adjust the crop area.
- Freely position the crop within the original image boundaries.
- Display crop boundaries clearly over the image.
- Update the image preview immediately as the crop changes.
- Support freely adjustable dimensions and aspect ratios rather than enforcing a fixed aspect ratio by default.

Aspect Ratio Locking

- Holding "Shift" while resizing the crop area should constrain the crop to its current aspect ratio.
- This functionality must work even when no aspect-ratio preset has been selected.
- The aspect ratio should remain consistent throughout the resizing operation.
- Releasing "Shift" should restore unrestricted resizing when using freeform mode.
- Aspect-ratio locking should work when resizing from any crop handle.
- Moving the crop area should not change its dimensions or aspect ratio.

3.4 Exposure and Contrast Adjustment

The user should be able to manually adjust exposure and contrast.

Keyboard controls:

Key| Action
"W"| Increase exposure
"S"| Decrease exposure
"D"| Increase contrast
"A"| Decrease contrast

Requirements:

- Adjustments should be incremental.
- Repeated adjustments should be supported.
- Current adjustment values should be visible in the interface.
- The image preview should update immediately.
- The user should be able to reset adjustments to the original values or automatically proposed values.

Adjustment increments should be sensible and configurable where practical.

3.5 On-Screen Controls

All keyboard functionality must also be accessible through visible GUI controls.

This includes:

- Previous and next image.
- Accept image.
- Reject image.
- Exposure increase and decrease.
- Contrast increase and decrease.
- Crop positioning and resizing.
- Any additional editing or navigation functionality.

Keyboard shortcuts should accelerate the workflow, not replace GUI functionality.

4. Metadata Editing

The application should allow users to edit image metadata before exporting.

4.1 Location Metadata

The user should be able to edit:

- Location name.
- Geographic coordinates (latitude and longitude).

Coordinates must support arbitrary precision.

The application must not enforce a particular coordinate granularity, number of decimal places, or fixed precision. Users should be able to enter coordinates with as many or as few decimal places as necessary.

4.2 Reusable Locations

The user should be able to create and manage a collection of reusable named locations.

Requirements:

- Create a location with a name and coordinates.
- Edit and delete previously configured locations.
- Assign a location to an individual image.
- Select a previously configured location to populate the current image's metadata.
- Apply a location to multiple images where practical.

For example, a user might configure:

- Local Nature Reserve — coordinates.
- Riverside Trail — coordinates.
- Backyard — coordinates.

4.3 Metadata Preservation

- Preserve existing image metadata wherever possible.
- Editing location information should not unnecessarily remove unrelated metadata.
- Exported images should contain updated metadata when the output format supports it.
- Geographic coordinates should be written using appropriate image metadata conventions, such as EXIF GPS fields.

5. Exporting Images

5.1 Export Workflow

Once the user has finished reviewing the imported images, they should be able to export all accepted images.

- Only accepted images should be exported.
- Rejected and unreviewed images should not be exported.
- Apply all final crop and enhancement adjustments.
- Include updated metadata.
- Keep original images untouched.

5.2 Output Directory

- Export images into an output folder.
- Allow the user to specify the output folder.
- Create the output folder if it does not already exist.
- Default to the original filenames.
- Handle filename conflicts safely without silently overwriting existing files.

5.3 Export Format and Quality

- Preserve the original image format where practical.
- Allow the user to configure JPEG output quality when applicable.
- Ensure exported image dimensions reflect the final crop.
- Retain relevant original metadata alongside user edits.

5.4 Export Summary

After exporting, report:

- Number of images imported.
- Number accepted.
- Number rejected.
- Number left unreviewed.
- Number successfully exported.
- Any images that failed to export, including the reason for failure.

6. User Interface and Usability

The application should have a simple, efficient desktop interface.

Suggested layout:

- Main viewing area: Displays the current image and crop boundaries.
- Editing controls: Exposure, contrast, and crop controls.
- Metadata panel: Location name and coordinates.
- Navigation controls: Previous, next, accept, and reject.
- Progress indicator: Shows progress through the imported collection.
- Status indicator: Clearly identifies whether the current image is accepted, rejected, or unreviewed.

The interface should prioritize the image itself and avoid unnecessary visual clutter.

The user should be able to review images efficiently without interacting with numerous dialogs.

7. Technical Requirements

- The application can be implemented in Python or another relatively simple language suitable for desktop GUI development.
- Favor straightforward, maintainable code over unnecessary architectural complexity.
- Use existing libraries or models for object detection and image processing wherever practical.
- Image processing should be reasonably responsive, with previews updating quickly during manual adjustments.
- Processing should not unnecessarily block the GUI.
- Original images must never be modified during review or editing.
- Handle large image collections without requiring all full-resolution images to remain in memory simultaneously.
- Handle individual processing and export failures gracefully without crashing or losing progress.

8. Additional Quality-of-Life Features

Desirable features where practical:

- Display a thumbnail list of imported images, with their review statuses.
- Allow the user to revisit previously reviewed images and modify their edits or acceptance status.
- Automatically preserve editing progress if the application closes before exporting.
- Provide a way to reset an image's edits to its original state.
- Provide a way to reset an image's edits to its automatically generated starting point.
- Allow comparison between the original and edited image.
- Allow zooming into images when inspecting crop boundaries and subject details.

9. Future Feature: GPS Track Import and Automatic Geotagging

Allow users to import a GPS track/path exported from eBird, using its embedded location and timestamp information to automatically assign geographic coordinates to photographs.

9.1 Track Import

- Allow the user to import a GPS track file containing a recorded route.
- Initially prioritize compatibility with GPS tracks exported from eBird.
- Support standard GPS track formats such as GPX where applicable.
- Extract recorded GPS coordinates and their associated timestamps.
- Preserve the original track data for use throughout the image-review session.

9.2 Automatic Photo Geotagging

The application should compare timestamps embedded in imported photographs against timestamps recorded along the imported GPS track.

Using the timestamps, the application should:

- Identify the corresponding position along the GPS track for each photograph.
- Interpolate coordinates between recorded GPS points when a photograph's timestamp falls between two track points.
- Automatically assign the resulting latitude and longitude to the photograph's metadata.
- Preserve the precision of the resulting coordinates without enforcing a fixed number of decimal places.

9.3 Time Synchronization

Camera clocks and GPS recording devices may not always have identical times.

Provide a way for the user to adjust the time difference between photographs and the GPS track.

For example, the user might specify that their camera clock was five minutes ahead of the GPS recording.

Requirements:

- Allow positive and negative time offsets.
- Make the offset easy to adjust.
- Allow the user to review the effect of the offset on assigned locations.
- Account for UTC timestamps, time zones, and timestamps without explicit time-zone information.
- Do not silently assume that two timestamps represent the same time zone.

9.4 User Review and Verification

- Automatically generated coordinates should be available for review before export.
- Allow the user to manually override automatically assigned coordinates.
- Allow the user to view the imported GPS track and the locations assigned to photographs on a map.
- Clearly indicate images that could not be matched to a GPS position.
- Do not assign coordinates when there is insufficient or unreliable track information.
- Allow the user to reprocess assignments after changing the time offset.

9.5 GPS Track Matching Accuracy

- Interpolate between nearby GPS points when appropriate.
- Avoid interpolating across excessively large gaps in the GPS recording.
- Avoid assigning locations outside the temporal coverage of the track unless a reliable matching method is available.
- Account for GPS recording interruptions and irregular sampling intervals.
- Make the maximum permitted interpolation gap configurable where practical.
- Clearly distinguish exact recorded GPS positions from interpolated positions.

9.6 Metadata Integration

- Write automatically determined coordinates into image GPS metadata during export.
- Allow automatically determined coordinates to work alongside the existing reusable named-location functionality.
- Preserve manually entered or previously assigned location information unless the user explicitly chooses to replace it.
- Allow the user to choose whether automatic geotagging should overwrite existing GPS coordinates.

9.7 Intended Workflow

1. Import a folder of photographs.
2. Import an eBird GPS track.
3. The application extracts timestamps and coordinates from the track.
4. The application compares image timestamps against track timestamps.
5. The application calculates and assigns coordinates to matching photographs.
6. The user reviews and optionally corrects assigned locations.
7. Accepted photographs are exported with their updated GPS metadata.

10. Future Feature: Crop Aspect-Ratio Presets

Allow users to select predefined aspect ratios when cropping images.

10.1 Built-in Presets

Include common aspect-ratio presets, such as:

Ratio| Orientation
1:1| Square
2:3| Portrait
3:2| Landscape
3:4| Portrait
4:3| Landscape
9:16| Vertical
16:9| Widescreen

The implementation may include additional commonly used ratios.

10.2 Preset Behavior

- Selecting a preset should constrain the crop area to the selected aspect ratio.
- The user should still be able to move and resize the crop freely within the selected ratio.
- The crop should remain within the original image boundaries.
- Switching presets should update the crop dimensions while attempting to preserve the current crop position and subject framing.
- Provide an unrestricted or freeform option that removes preset constraints.

10.3 Custom Aspect Ratios

Where practical, allow users to enter their own aspect ratios.

For example:

- 5:4
- 7:5
- 5:7

Custom ratios should behave identically to built-in presets.

10.4 Integration with Shift Resizing

- Holding "Shift" while resizing should lock the current crop aspect ratio, whether that ratio comes from a preset, a custom ratio, or unrestricted manual cropping.
- Selecting a preset should constrain resizing even when "Shift" is not held.
- In unrestricted mode, releasing "Shift" should allow the user to freely change the crop's aspect ratio again.
- The interface should clearly indicate whether a preset or freeform mode is active.

11. Core Design Principles

1. User control: Automatic processing provides a starting point and never prevents manual adjustments.
2. Non-destructive editing: Original files remain unchanged.
3. Explicit acceptance: Only explicitly accepted images are exported.
4. Efficient workflow: Keyboard shortcuts make reviewing large collections fast.
5. Metadata integrity: Existing metadata is preserved wherever possible.
6. Simplicity: Avoid unnecessary features, dependencies, and complicated configuration.
7. Accuracy: Automatic cropping, image enhancement, and geotagging should avoid making unreliable assumptions.
8. Extensibility: Future features should be accommodated without unnecessarily complicating the initial application.

12. Implementation Flexibility

The specification describes the desired functionality, not a mandatory implementation.

The implementation AI/developer should be free to choose:

- The programming language and GUI framework.
- Object detection models and image-processing libraries.
- Internal data structures and project/session formats.
- The most appropriate approach to image preview rendering.
- GPS track parsing and interpolation libraries.
- The implementation of aspect-ratio presets and crop constraints.
- Additional implementation details that improve reliability and usability.

Prefer simple, established solutions over reinventing existing functionality.

Future features should be considered when designing the application, but they should not unnecessarily complicate the initial implementation.
