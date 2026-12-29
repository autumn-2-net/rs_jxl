use super::*;
use crate::modular::palette::{PaletteMapping, PaletteOrder, PaletteTools};
use crate::modular::source_options::SourceBuffering;
use crate::tools::lz77::SourceQuickMode;
use crate::{PixelData, PixelLayout};

fn image(width: u32, height: u32, layout: PixelLayout) -> Image {
    Image::new(
        width,
        height,
        layout,
        PixelData::U8(vec![
            31;
            width as usize * height as usize * layout.channels()
        ]),
    )
    .unwrap()
}

#[test]
fn ordinary_e9_and_e10_enable_all_three_tools_without_patch_or_search() {
    for layout in [
        PixelLayout::Gray,
        PixelLayout::GrayAlpha,
        PixelLayout::Rgb,
        PixelLayout::Rgba,
    ] {
        let image = image(32, 32, layout);
        for effort in 1..=11 {
            let params = CandidateParams::default().backend(effort).unwrap();
            let projected = project_native(&params, &image, &EncodeOptions::default()).unwrap();
            let expected = match effort {
                9 | 10 => 2,
                _ => 0,
            }
            .min(layout.channels() - 1);
            assert_eq!(projected.training.previous_channels, expected);
            let expected_properties: &[u32] = match (effort, expected) {
                (_, 0) => &[],
                (_, 1) => &[16, 17, 18, 19],
                (9, 2) => &[17, 19, 21, 23],
                (10, 2) => &[16, 17, 18, 19, 20, 21, 22, 23],
                _ => unreachable!(),
            };
            assert_eq!(
                projected.training.properties.get(16..).unwrap_or_default(),
                expected_properties
            );
            let options = projected.exact_options().unwrap();
            assert_eq!(options.modular.previous_channels, expected);
            assert_eq!(
                options.modular.sampling.as_ref().unwrap().previous_channels,
                expected
            );
            if let Some(lz) = &options.modular.source_lz77 {
                assert_eq!(
                    lz.quick,
                    if matches!(effort, 9 | 10) {
                        SourceQuickMode::Sparse
                    } else {
                        SourceQuickMode::Off
                    }
                );
            }
            let tools = options.modular.palette_policy.unwrap().tools;
            let expected = if (7..=10).contains(&effort) {
                (PaletteOrder::ScreenedRuns, PaletteMapping::Flat)
            } else {
                (PaletteOrder::Default, PaletteMapping::Tree)
            };
            assert_eq!((tools.order, tools.mapping), expected);
        }
    }
}

#[test]
fn e10_auto_distributes_large_wide_frames_and_respects_overrides() {
    let wide = Image::new(
        2049,
        256,
        PixelLayout::Gray,
        PixelData::U16(vec![0; 2049 * 256]),
    )
    .unwrap();
    let small = image(2049, 256, PixelLayout::Gray);
    let mut params = CandidateParams::default().backend(10).unwrap();
    let mut base = EncodeOptions {
        threads: 4,
        ..Default::default()
    };
    let project = |params: &CandidateParams, image: &Image, base: &EncodeOptions| {
        project_native(params, image, base)
            .unwrap()
            .exact_options()
            .unwrap()
            .modular
    };
    let local = project(&params, &wide, &base);
    assert!(local.entropy_options.streaming_mode);
    assert!(local.palette_policy.unwrap().groupwise);
    assert_eq!(local.predictor, Predictor::Variable);
    assert!(local.source_gather.is_none());
    let shared = project(&params, &small, &base);
    assert!(!shared.entropy_options.streaming_mode);
    assert!(shared.parallel_weighted && shared.source_ma_parallel.subtrees);
    assert_eq!(shared.source_gather.unwrap().workers, 4);
    base.modular.source_tool_defaults = false;
    assert!(
        !project(&params, &wide, &base)
            .entropy_options
            .streaming_mode
    );
    base.modular.source_tool_defaults = true;
    params.buffering = SourceBuffering::FullFrame;
    assert!(
        !project(&params, &wide, &base)
            .entropy_options
            .streaming_mode
    );
    params.buffering = SourceBuffering::Auto;
    params.patches = Override::On;
    assert!(
        !project(&params, &wide, &base)
            .entropy_options
            .streaming_mode
    );
}

#[test]
fn default_tools_cover_fullframe_streaming_and_patch_atlas() {
    let image = image(385, 257, PixelLayout::Rgb);
    for (effort, buffering, responsive, patch, streaming) in [
        (9, SourceBuffering::FullFrame, false, Override::Off, false),
        (9, SourceBuffering::Streaming, false, Override::Off, true),
        (9, SourceBuffering::FullFrame, true, Override::Off, false),
        (9, SourceBuffering::Auto, false, Override::On, false),
        (10, SourceBuffering::Streaming, false, Override::Off, true),
        (10, SourceBuffering::Auto, false, Override::On, false),
    ] {
        let mut params = CandidateParams::default().backend(effort).unwrap();
        params.group_size_shift = Some(0);
        params.buffering = buffering;
        params.responsive = responsive;
        params.patches = patch;
        let options = project_native(&params, &image, &EncodeOptions::default())
            .unwrap()
            .exact_options()
            .unwrap();
        assert_eq!(options.modular.entropy_options.streaming_mode, streaming);
        assert_eq!(options.modular.previous_channels, 2);
        let sampling = options.modular.sampling.as_ref().unwrap();
        let expected: &[usize] = if effort == 9 {
            &[17, 19, 21, 23]
        } else {
            &[16, 17, 18, 19, 20, 21, 22, 23]
        };
        assert_eq!(&sampling.properties[16..], expected);
        assert_eq!(
            options.modular.source_lz77.as_ref().unwrap().quick,
            SourceQuickMode::Sparse
        );
        let palette = options.modular.palette_policy.as_ref().unwrap();
        assert_eq!(palette.groupwise, streaming);
        assert_eq!(palette.tools.order, PaletteOrder::ScreenedRuns);
        if patch == Override::On {
            let policy = options.source_patch_reference.unwrap();
            assert_eq!(policy.sampling.max_previous_channels, 2);
            let reference = policy.resolve(&image).unwrap();
            assert_eq!(reference.modular.previous_channels, 2);
            assert_eq!(
                &reference.modular.sampling.as_ref().unwrap().properties[16..],
                expected
            );
            assert_eq!(
                reference.modular.source_lz77.unwrap().quick,
                SourceQuickMode::Sparse
            );
            assert_eq!(
                reference.modular.palette_policy.unwrap().tools.order,
                PaletteOrder::ScreenedRuns
            );
        }
    }
}

#[test]
fn default_optout_and_explicit_zero_or_tool_overrides_are_preserved() {
    check_tool_overrides(9, 2);
    check_tool_overrides(10, 2);
}

fn check_tool_overrides(effort: u8, automatic: usize) {
    let image = image(32, 32, PixelLayout::Rgb);
    for enabled in [false, true] {
        let mut params = CandidateParams::default().backend(effort).unwrap();
        let mut base = EncodeOptions::default();
        base.modular.source_tool_defaults = enabled;
        let actual = project_native(&params, &image, &base)
            .unwrap()
            .exact_options()
            .unwrap();
        assert_eq!(
            actual.modular.previous_channels,
            if enabled { automatic } else { 0 }
        );
        assert_eq!(
            actual.modular.source_lz77.unwrap().quick,
            if enabled {
                SourceQuickMode::Sparse
            } else {
                SourceQuickMode::Off
            }
        );
        assert_eq!(
            actual.modular.palette_policy.unwrap().tools.order,
            if enabled {
                PaletteOrder::ScreenedRuns
            } else {
                PaletteOrder::Default
            }
        );
        // Independent opt-out: the previous MA defaults and patch gather remain on.
        assert_eq!(
            actual.modular.tree_learning,
            crate::modular::ma_train::TreeLearning::Symmetric
        );
        assert!(actual.modular.refinement.offsets.is_some());
        assert!(actual.source_patch_parallel_gather);
        base.modular.source_lz77 = Some(SourceConfig {
            quick: SourceQuickMode::Off,
            ..Default::default()
        });
        base.modular.palette_policy = Some(PaletteOptions {
            tools: PaletteTools {
                order: PaletteOrder::RunFrequency,
                ..Default::default()
            },
            ..Default::default()
        });
        for count in [0, 1, 2] {
            params.max_properties = Some(count);
            params.patches = Override::On;
            let actual = project_native(&params, &image, &base)
                .unwrap()
                .exact_options()
                .unwrap();
            assert_eq!(actual.modular.previous_channels, usize::from(count));
            assert_eq!(
                actual.modular.sampling.as_ref().unwrap().properties.len(),
                16 + 4 * usize::from(count)
            );
            assert_eq!(
                actual.modular.source_lz77.unwrap().quick,
                SourceQuickMode::Off
            );
            assert_eq!(
                actual.modular.palette_policy.unwrap().tools.order,
                PaletteOrder::RunFrequency
            );
            let atlas = actual
                .source_patch_reference
                .unwrap()
                .resolve(&image)
                .unwrap();
            assert_eq!(atlas.modular.previous_channels, usize::from(count));
            assert_eq!(
                atlas.modular.source_lz77.unwrap().quick,
                SourceQuickMode::Off
            );
            assert_eq!(
                atlas.modular.palette_policy.unwrap().tools.order,
                PaletteOrder::RunFrequency
            );
        }
    }
}
