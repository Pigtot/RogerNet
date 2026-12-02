# RogerNet Studio · English (U.S.) store copy

## App name

RogerNet Studio

## Subtitle

Tennis replay and forecasts

## Promotional text

Pause a rally, predict where the ball will go, then watch the point unfold. Three models see the same ball marks. Which one came closest?

## Description

Where will the ball be one second from now? Pause a tennis point and let three models make their guesses. Hold the forecasts, jump to the target frame and see how far each guess landed from the observed ball in the picture.

Start with two short spectator recordings. On the Viña del Mar clay court, watch the predicted paths separate as Juan Mónaco and Carlos Berlocq play. Try a second camera angle on the Novak Djokovic point. The height graph follows the ball up and down the picture, and the player trails show estimated movement from earlier foot positions.

Open your own movie, step through it one frame at a time and mark the ball with the pen. Save your marks to revisit the same shot. The models run on your Mac, and the included matches work offline.

Sample footage by Vicente Alti (CC BY 3.0) and JC (CC BY-SA 2.0). Source links and full credits are available in RogerNet Help.

## Keywords

ball,trajectory,rally,video,frame,motion,analysis,tracking,court,coaching,playback,prediction

## App Review notes

The two sample videos, ball and player marks, and four Core ML models are bundled. No account or network connection is needed. The following steps use the first sample and take about a minute.

1. Select Juan Mónaco vs. Carlos Berlocq in the match library. It opens paused at 0:04.00. If you have already played the match, select the other sample and switch back.
2. In the Forecast inspector, turn on Compare models and set Ball look-ahead to 1 s. The square, triangle and diamond identify the Transformer, GRU and PINN endpoints.
3. Select Hold forecast, then Review scoring frame. The models keep the forecasts they issued at 0:04.00. The inspector shows “Scored mark at 5.005 s” and errors of about 288, 225 and 221 source-image pixels respectively. View exact target takes you to the requested look-ahead time.
4. Select Resume live to issue new forecasts, or choose Novak Djokovic in the sidebar to try the second clip. Space plays or pauses. Comma and period move by one video frame.

Movies opened from File > Open Movie stay on the Mac. With playback paused, use the pen to mark the ball. Help > RogerNet Help explains the controls, local storage and third-party credits.

## Optional App Store featuring nomination

**Nomination name**

RogerNet Studio launch on Mac

**Type and platform**

App Launch · macOS

**Nomination description**

How do you show someone what a machine learning model gets wrong? RogerNet Studio lets them freeze a guess before a tennis ball arrives. On a clay-court rally, three models read the same earlier ball marks and take different paths. A single click reveals the target frame. The viewer can see the miss on the court and read its distance in pixels. The same experiment works on a home recording, one frame at a time. Both sample rallies and all four Core ML models fit in the Mac app and work offline.

**Helpful details**

Each model has its own endpoint shape as well as a color. The comparison holds the same input and target time fixed for all three models. The second camera angle makes it easy to see how a change in viewpoint alters the forecasting problem.

**Supplemental material**

[Native viewer and sample workflow](https://github.com/Pigtot/RogerNet/tree/main/macos/RogerNet)

The publisher chooses the launch date, territories and app record. Apple recommends submitting a nomination at least three weeks ahead of the planned launch. [Nomination process](https://developer.apple.com/help/app-store-connect/manage-featuring-nominations/nominate-your-app-for-featuring/) · [Field limits](https://developer.apple.com/help/app-store-connect/reference/nominations/nominations-template/)
