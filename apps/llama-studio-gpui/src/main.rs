mod assets;
mod ui;

use gpui::*;

fn main() {
    gpui_kit::application()
        .with_assets(assets::AppAssets)
        .run(|cx: &mut App| {
            gpui_kit::init(cx);

            let bounds = Bounds::centered(None, size(px(1200.), px(800.)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(640.), px(420.))),
                app_id: Some("llama-studio".to_string()),
                ..Default::default()
            };

            gpui_kit::open_window(options, cx, |window, cx| {
                let view = cx.new(|cx| ui::app_view::LlamaStudioApp::new(window, cx));
                view.update(cx, |app, cx| {
                    // Start the router-mode llama-server (or reuse an existing one),
                    // then wait for health and populate the model dropdown.
                    app.start_managed_server(window, cx);
                });
                view
            })
            .detach();
            cx.activate(true);
        });
}
